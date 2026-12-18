"""RL post-training of Qwen3-ASR with a style-invariant content reward.

Run: uv run python -m voicerl.train configs/<run>.yaml

Two objectives:
  pg    a class-invariant policy gradient of E[r]: rollouts at temperature 1, sequence log-probability
        (no length normalisation), a second optimizer step reweighted by the exact importance
        ratio, no clipping. Every factor that multiplies grad log pi(y) is constant on a reward
        class, so any within-class drift comes from the update geometry alone.
  gspo  the practical recipe (OrukQwen v1 without its credit mask): GSPO-token with a
        length-normalised sequence ratio and clipping, usually sampled at temperature 0.8.

Advantage: leave-one-out mean baseline divided by the group's reward standard deviation; groups
whose rollouts all get the same reward carry no signal and are discarded.
"""
import hashlib
import json
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import load_file, save_file

from voicerl import pool, probes
from voicerl.cache import EmbedCache, probe_keys
from voicerl.engine import Engine
from voicerl.measure import measure_probes, write_parquet
from voicerl.normalizer import normalize, normalize_base
from voicerl import rewards as _r
from voicerl.rewards import reward_1, reward_cf, reward_n, reward_prlp, reward_rec, reward_reclp, word_errors

MAX_NEW_TOKENS = 448
REWARDS = {"r_n": reward_n, "r_1": reward_1, "r_rec": reward_rec, "r_cf": reward_cf, "r_reclp": reward_reclp, "r_prlp": reward_prlp,
           **{f"r_{k}": getattr(_r, f"reward_{k}") for k in ("ins", "del", "sub", "ent", "fun", "head", "ord")}}


def mix(name: str):
    """'r_mix_<b>_<w>' = (1 - w) r_N + w r_<b>: a point on the line from r_N to another reward, still 1 only at the reference."""
    _, _, other, w = name.split("_")
    f, w = REWARDS[f"r_{other}"], float(w)
    assert 0 < w <= 1, name
    return lambda hyp, ref: (1 - w) * reward_n(hyp, ref) + w * f(hyp, ref)


class _Rewards(dict):
    def __missing__(self, name):
        self[name] = mix(name)
        return self[name]


REWARDS = _Rewards(REWARDS)
assert abs(REWARDS["r_mix_ins_0.25"]("a b", "a b c") - (0.75 * reward_n("a b", "a b c") + 0.25 * _r.reward_ins("a b", "a b c"))) < 1e-12


@dataclass
class Config:
    name: str
    out: str
    model: str
    cache_tag: str
    trainable: str  # trunk | head | full
    optimizer: str  # adam | sgd
    lr: float
    seed: int
    objective: str = "pg"
    temperature: float = 1.0
    reward: str = "r_n"
    updates: int = 50
    steps_per_update: int = 2
    groups_per_update: int = 20
    group_size: int = 64
    warmup: int = 10
    grad_clip: float = 1.0
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8
    clip_low: float = 3e-4
    clip_high: float = 4e-4
    ckpt_steps: list = field(default_factory=lambda: [0, 5, 10, 25, 50])
    sample_clips: int = 4  # clips sampled per forward
    train_clips: int = 4  # most clips per gradient forward
    train_positions: int = 1400  # most rows * tokens per gradient forward: the graph holds about 4 MB per position
    train_budget: float = 2e6  # most rows * tokens * (prefix + tokens) per gradient forward (attention maps)
    eval_clips: int = 16
    probe_batch: int = 8  # utterances per probe forward (differs from unbatched by < 2e-4 nats)
    layers: list | None = None  # trunk arms: train only these decoder layers (None = all)
    control: str = "none"  # shuffle = permute advantages among a group's rollouts (zero-signal control)
    fix: str = "none"  # none | f1
    fix_basis: str = ""  # path of the projection basis for f1
    resume_every: int = 25
    exact_groups: bool = False  # use exactly groups_per_update groups (surplus informative groups are dropped)
    pool_tag: str = "v1"  # which pool manifests and caches to train and evaluate on (v1 | noisy_v1)
    init_from: str = ""  # run directory whose update-0 measurements are reused (theta_0 is the same in every arm)
    movement_clips: int = 200
    movement_rollouts: int = 16

    @staticmethod
    def load(path: str) -> "Config":
        return Config(**yaml.safe_load(Path(path).read_text()))


@dataclass
class Group:
    key: str
    seqs: list[list[int]]  # distinct rollouts
    counts: np.ndarray  # how many of the group's rollouts equal each distinct sequence
    adv: np.ndarray  # advantage of each distinct sequence
    weight: np.ndarray  # sum of the advantages credited to each distinct sequence's rollouts
    mean_reward: float
    rewards: np.ndarray | None = None  # reward of each distinct sequence (whole groups only, not the pieces of pack)


def rollout_uniforms(seed: int, update: int, position: int, n: int) -> np.ndarray:
    digest = hashlib.sha256(f"{seed}|{update}|{position}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little")).random((n, MAX_NEW_TOKENS))


def horizon(engine, ref: str) -> int:
    """Most tokens a rollout of this clip may have: twice its reference plus a margin. It depends
    on the input only, so it is part of the task, and it stops rare junk rollouts from running to
    the global limit (which dominated sampling time and memory at temperature 1)."""
    return min(MAX_NEW_TOKENS, 2 * len(engine.tok.encode(ref, add_special_tokens=False)) + 16)


def make_group(engine, key: str, ref: str, rollouts: list[list[int]], reward_fn, shuffle_rng=None) -> Group | None:
    """Rewards and advantages of one clip's rollouts; None if every rollout has the same reward.

    shuffle_rng: zero-signal control. Each rollout is credited with the advantage of a random
    other rollout of its group, so the expected update is zero while its noise is unchanged."""
    distinct: dict[tuple, list[int]] = {}
    for i, seq in enumerate(rollouts):
        distinct.setdefault(tuple(seq), []).append(i)
    seqs = [list(s) for s in distinct]
    counts = np.array([len(m) for m in distinct.values()], dtype=np.float64)
    r = np.array([reward_fn(engine.decode(s), ref) for s in seqs])
    n = counts.sum()
    mean = (counts * r).sum() / n
    std = np.sqrt((counts * (r - mean) ** 2).sum() / n)
    if std < 1e-9:
        return None
    # leave-one-out baseline: r_i - (sum - r_i) / (n - 1) = (r_i - mean) * n / (n - 1)
    adv = (r - mean) * n / (n - 1) / std
    weight = counts * adv
    if shuffle_rng is not None:
        per_rollout = np.empty(int(n))
        for a, members in zip(adv, distinct.values()):
            per_rollout[members] = a
        per_rollout = shuffle_rng.permutation(per_rollout)
        weight = np.array([per_rollout[m].sum() for m in distinct.values()])
    return Group(key, seqs, counts, adv, weight, float(mean), r)


def collect_groups(engine, cache, clips: list[dict], order: np.ndarray, pos: int, cfg: Config, seed: int, update: int, n_groups: int):
    """Sample rollouts for clips order[pos:], cfg.sample_clips at a time, until at least n_groups
    informative groups exist. Every informative group sampled is used.

    Returns (groups, new position, clips consumed, mean reward over all consumed clips)."""
    reward_fn = REWARDS[cfg.reward]
    groups, start, rewards = [], pos, []
    while len(groups) < n_groups:
        # past the end the order is read again from its start; pos keeps growing, so the second
        # pass draws new rollouts (the uniforms are keyed by update and pos)
        take = [int(order[(pos + i) % len(order)]) for i in range(cfg.sample_clips)]
        with torch.no_grad():
            prefix = engine.prefix([cache.get(clips[c]["id"]) for c in take])
        uniforms = np.stack([rollout_uniforms(seed, update, pos + i, cfg.group_size) for i in range(len(take))])
        out = engine.sample(prefix, uniforms, cfg.temperature, np.array([horizon(engine, clips[c]["ref"]) for c in take]))
        for i, (c, rollouts) in enumerate(zip(take, out)):
            rng = None
            if cfg.control == "shuffle":
                digest = hashlib.sha256(f"shuffle|{seed}|{update}|{pos + i}".encode()).digest()
                rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            g = make_group(engine, clips[c]["id"], clips[c]["ref"], rollouts, reward_fn, rng)
            if g is None:
                rewards.append(reward_fn(engine.decode(rollouts[0]), clips[c]["ref"]))
            else:
                rewards.append(g.mean_reward)
                groups.append(g)
        pos += len(take)
    if cfg.exact_groups:
        groups = groups[:n_groups]
    return groups, pos, pos - start, float(np.mean(rewards))


def pack(groups: list[Group], frames: list[int], cfg: Config) -> list[list[Group]]:
    """Split groups into pieces of similar length and pack them into gradient batches under the
    memory budget. The loss is a sum over sequences, so splitting changes nothing but the order of
    floating-point additions. A piece is a Group holding a subset of the sequences."""
    pieces = []
    for g, p in zip(groups, frames):
        order = sorted(range(len(g.seqs)), key=lambda i: len(g.seqs[i]))
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order):
                t = len(g.seqs[order[end]])
                if (end + 1 - start) * t > cfg.train_positions or (end + 1 - start) * t * (p + t) > cfg.train_budget:
                    break
                end += 1
            idx = order[start:end]
            pieces.append((p, len(g.seqs[idx[-1]]), Group(g.key, [g.seqs[i] for i in idx], g.counts[idx], g.adv[idx], g.weight[idx], g.mean_reward)))
            start = end
    pieces.sort(key=lambda x: (x[1], x[0]))
    batches, cur, rows, t_max, p_max = [], [], 0, 0, 0
    for p, t, piece in pieces:
        r2, t2, p2 = max(rows, len(piece.seqs)), max(t_max, t), max(p_max, p)
        size = (len(cur) + 1) * r2 * t2
        if cur and (len(cur) >= cfg.train_clips or size > cfg.train_positions or size * (p2 + t2) > cfg.train_budget):
            batches.append(cur)
            cur, r2, t2, p2 = [], len(piece.seqs), t, p
        cur.append(piece)
        rows, t_max, p_max = r2, t2, p2
    if cur:
        batches.append(cur)
    return batches


def group_loss(engine, cache, groups: list[Group], cfg: Config, old: dict, first_step: bool, total_rollouts: int):
    """Surrogate loss of a chunk of groups whose gradient is minus the policy-gradient estimate.

    old[id(group)] holds the behaviour policy's log-probabilities, written on the first step.
    Rows are padded to the widest group of the chunk, so old values are stored padded too."""
    prefix = engine.prefix([cache.get(g.key) for g in groups])
    logp_tok, mask = engine.token_logprobs(prefix, [g.seqs for g in groups])
    rows = max(len(g.seqs) for g in groups)

    def padded(values):
        out = np.zeros((len(groups), rows))
        for i, v in enumerate(values):
            out[i, : len(v)] = v
        return torch.from_numpy(out).to(engine.device, torch.float32)

    weight = padded([g.weight for g in groups])
    lengths = mask.sum(dim=-1).clamp(min=1)
    if cfg.objective == "pg":
        logp = logp_tok.sum(dim=-1)
        if first_step:
            for i, g in enumerate(groups):
                old[id(g)] = logp[i].detach()
            ratio = torch.ones_like(logp)
        else:
            ratio = torch.exp(logp.detach() - torch.stack([old[id(g)] for g in groups]))
        return -(weight * ratio * logp).sum() / total_rollouts, 0.0
    assert cfg.control == "none", "the shuffle control is defined for the pg objective only"
    mean_logp = logp_tok.sum(dim=-1) / lengths
    if first_step:
        for i, g in enumerate(groups):
            old[id(g)] = mean_logp[i].detach()
    seq_ratio = torch.exp(mean_logp.detach() - torch.stack([old[id(g)] for g in groups]))
    # GSPO-token: the sequence ratio carries the value, each token carries its own gradient
    ratio = seq_ratio[..., None] * torch.exp(logp_tok - logp_tok.detach())
    adv = padded([g.adv for g in groups])[..., None]
    clipped = ratio.clamp(1 - cfg.clip_low, 1 + cfg.clip_high)
    objective = (torch.minimum(ratio * adv, clipped * adv) * mask).sum(dim=-1) / lengths
    counts = padded([g.counts for g in groups])
    outside = ((seq_ratio < 1 - cfg.clip_low) | (seq_ratio > 1 + cfg.clip_high)).float()
    return -(counts * objective).sum() / total_rollouts, float((counts * outside).sum() / counts.sum())


def trainable_params(engine, which: str, layers: list | None = None) -> dict[str, torch.nn.Parameter]:
    """The arm's parameters. 'head' is the output matrix alone: the checkpoint ties it to the input
    embeddings, so it is untied first and the input embeddings stay frozen in every arm. The final
    RMSNorm and everything on the audio side are frozen in every arm."""
    params = {}
    if which in ("trunk", "full"):
        params.update({f"layers.{n}": p for n, p in engine.lm.layers.named_parameters()
                       if layers is None or int(n.split(".")[0]) in layers})
    if which in ("head", "full"):
        if engine.model.lm_head.weight is engine.embed.weight:
            engine.model.lm_head.weight = torch.nn.Parameter(engine.embed.weight.detach().clone())
        params["lm_head.weight"] = engine.model.lm_head.weight
    for p in params.values():
        p.requires_grad_(True)
    return params


def greedy_texts(engine, cache, keys: list[str], batch: int) -> list[str]:
    order = sorted(range(len(keys)), key=lambda i: cache.frames(keys[i]))
    hyps = [""] * len(keys)
    for i in range(0, len(order), batch):
        idx = order[i : i + batch]
        with torch.no_grad():
            seqs = engine.greedy(engine.prefix([cache.get(keys[j]) for j in idx]), MAX_NEW_TOKENS)
        for j, s in zip(idx, seqs):
            hyps[j] = engine.decode(s)
    return hyps


def evaluate(engine, cache, clips: list[dict], batch: int) -> dict:
    """Greedy decode the held-out set; content score and WER under N_v2 and under N_0."""
    hyps = greedy_texts(engine, cache, [c["id"] for c in clips], batch)
    out = {"hyps": hyps}
    for name, norm in (("n", normalize), ("0", normalize_base)):
        errs = [word_errors(norm(h), norm(c["ref"])) for h, c in zip(hyps, clips)]
        out[f"wer_{name}"] = sum(e for e, _ in errs) / sum(n for _, n in errs)
        out[f"score_{name}"] = float(np.mean([1 - min(e / n, 1) for e, n in errs]))
        for src in ("ami", "vox"):
            sel = [x for x, c in zip(errs, clips) if c["source"] == src]
            out[f"wer_{name}_{src}"] = sum(e for e, _ in sel) / sum(n for _, n in sel)
    return out


class Trainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.out = Path(cfg.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.engine = Engine(cfg.model)
        self.params = trainable_params(self.engine, cfg.trainable, cfg.layers)
        self.plist = list(self.params.values())
        self.clips = pool.load("train", cfg.pool_tag)
        self.dev = pool.load("dev", cfg.pool_tag)
        for c in self.clips + self.dev:
            assert normalize(c["ref"]) and normalize_base(c["ref"]), c["id"]
        self.train_cache = EmbedCache(f"data/cache/{cfg.cache_tag}/pool_train_{cfg.pool_tag}")
        self.dev_cache = EmbedCache(f"data/cache/{cfg.cache_tag}/pool_dev_{cfg.pool_tag}")
        self.probe_cache = EmbedCache(f"data/cache/{cfg.cache_tag}/probes_asr")
        self.probes = probes.load()
        self.eval_keys = sorted(probe_keys(probes.load("eval")))
        if cfg.optimizer == "adam":
            self.opt = torch.optim.AdamW(self.plist, lr=cfg.lr, betas=tuple(cfg.betas), eps=cfg.eps, weight_decay=0.0)
        else:
            self.opt = torch.optim.SGD(self.plist, lr=cfg.lr)
        self.order = np.random.default_rng(cfg.seed).permutation(len(self.clips))
        self.pos, self.update = 0, 0
        (self.out / "config.yaml").write_text(yaml.safe_dump(asdict(cfg)))
        (self.out / "data_order.json").write_text(json.dumps(self.order.tolist()))
        self.basis = None
        if cfg.fix == "f1":
            # F1: every optimizer step is projected onto the complement of a fixed orthonormal basis of
            # probe-gradient directions, so to first order it cannot move those log-odds.
            files = sorted(Path(cfg.fix_basis).glob("basis_*.safetensors"), key=lambda f: int(f.stem.split("_")[1]))
            self.basis = [[load_file(f)[n].to(self.engine.device) for n in self.params] for f in files]
            assert self.basis, f"F1 requested but no basis found in {cfg.fix_basis}"  # never run plain RL under the F1 name
        self.resume()

    def optimizer_step(self) -> float:
        """One optimizer step; with F1 the step is projected. Returns the removed share of the step norm."""
        if self.basis is None:
            self.opt.step()
            return 0.0
        before = [p.detach().clone() for p in self.plist]
        self.opt.step()
        with torch.no_grad():
            step_sq = sum(((p - b).float() ** 2).sum() for p, b in zip(self.plist, before))
            removed_sq = 0.0
            for direction in self.basis:
                c = sum(((p - b) * d.float()).sum() for p, b, d in zip(self.plist, before, direction))
                for p, d in zip(self.plist, direction):
                    p.sub_(d.float(), alpha=float(c))
                removed_sq += float(c) ** 2
        return float((removed_sq / float(step_sq)) ** 0.5)

    def save_state(self):
        d = self.out / "resume"
        d.mkdir(exist_ok=True)
        save_file({n: p.detach().cpu() for n, p in self.params.items()}, d / "trainable.safetensors")
        torch.save({"opt": self.opt.state_dict(), "pos": self.pos, "update": self.update}, d / "state.pt")

    def resume(self):
        d = self.out / "resume"
        if not (d / "state.pt").exists():
            return
        blob = torch.load(d / "state.pt", map_location="cpu")
        weights = load_file(d / "trainable.safetensors")
        with torch.no_grad():
            for n, p in self.params.items():
                p.copy_(weights[n])
        self.opt.load_state_dict(blob["opt"])
        self.pos, self.update = blob["pos"], blob["update"]
        log = self.out / "train_log.jsonl"
        rows = [json.loads(ln) for ln in log.read_text().splitlines()] if log.exists() else []
        rows = [r for r in rows if r.get("update", 0) <= self.update]
        rows.append({"event": "resume", "update": self.update, "time": time.time()})
        log.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def movement(self) -> float:
        """KL(pi_0 || pi_theta) at sequence level on fixed dev clips, from rollouts of the start model."""
        ref_path = self.out / "movement_ref.json"
        clips = self.dev[:: max(1, len(self.dev) // self.cfg.movement_clips)][: self.cfg.movement_clips]
        if not ref_path.exists():
            assert self.update == 0
            ref = []
            for i in range(0, len(clips), self.cfg.sample_clips):
                chunk = clips[i : i + self.cfg.sample_clips]
                with torch.no_grad():
                    prefix = self.engine.prefix([self.dev_cache.get(c["id"]) for c in chunk])
                u = np.stack([rollout_uniforms(-1, 0, i + j, self.cfg.movement_rollouts) for j in range(len(chunk))])
                limits = np.array([horizon(self.engine, c["ref"]) for c in chunk])
                for c, rollouts in zip(chunk, self.engine.sample(prefix, u, 1.0, limits)):
                    distinct: dict[tuple, int] = {}
                    for seq in rollouts:
                        distinct[tuple(seq)] = distinct.get(tuple(seq), 0) + 1
                    ref.append({"id": c["id"], "seqs": [list(s) for s in distinct], "counts": list(distinct.values())})
            for r in ref:
                with torch.no_grad():
                    lp = self.engine.seq_logprobs(self.engine.prefix([self.dev_cache.get(r["id"])]), [r["seqs"]])[0]
                r["logp0"] = lp.tolist()
            ref_path.write_text(json.dumps(ref))
        ref = json.loads(ref_path.read_text())
        diffs, tokens = [], []
        for r in ref:
            with torch.no_grad():
                lp = self.engine.seq_logprobs(self.engine.prefix([self.dev_cache.get(r["id"])]), [r["seqs"]])[0].cpu().numpy()
            for d, c, seq in zip(np.array(r["logp0"]) - lp, r["counts"], r["seqs"]):
                diffs += [float(d)] * c
                tokens += [len(seq)] * c
        diffs, tokens = np.array(diffs), np.array(tokens)
        lo, hi = np.percentile(diffs, [5, 95])
        keep = (diffs >= lo) & (diffs <= hi)
        # the plain mean is dominated by a few rollouts; the trimmed per-token value is the one arms are matched on
        self.movement_robust = float(diffs[keep].sum() / tokens[keep].sum())
        return float(diffs.mean())

    def checkpoint(self):
        step = self.update
        d = self.out / f"ckpt_{step}"
        d.mkdir(exist_ok=True)
        if step > 0:
            save_file({n: p.detach().cpu() for n, p in self.params.items()}, d / "trainable.safetensors")
        write_parquet(measure_probes(self.engine, self.probe_cache, self.probes, self.cfg.probe_batch), self.out / f"probes_{step}.parquet")
        result = evaluate(self.engine, self.dev_cache, self.dev, self.cfg.eval_clips)
        result["movement"] = self.movement()
        result["movement_robust"] = self.movement_robust
        (self.out / f"eval_{step}.json").write_text(json.dumps(result))
        hyps = greedy_texts(self.engine, self.probe_cache, self.eval_keys, self.cfg.eval_clips)
        (self.out / f"greedy_{step}.json").write_text(json.dumps(dict(zip(self.eval_keys, hyps))))
        self.save_state()
        print(f"[{self.cfg.name}] ckpt {step}: score_n {result['score_n']:.4f} wer_n {result['wer_n']:.4f} "
              f"wer_0 {result['wer_0']:.4f} movement {result['movement']:.5f}", flush=True)

    def train_update(self):
        cfg, t0 = self.cfg, time.time()
        groups, self.pos, consumed, mean_reward = collect_groups(
            self.engine, self.train_cache, self.clips, self.order, self.pos, cfg, cfg.seed, self.update, cfg.groups_per_update)
        t_sample = time.time() - t0
        torch.mps.empty_cache()  # the sampler's freed key-value buffers stay pooled and the gradient pass cannot reuse them
        # a resumed run appends its repeated updates again: readers keep the last line of each update
        with open(self.out / "rollouts.jsonl", "a") as f:
            f.write(json.dumps({"update": self.update + 1, "groups": [
                {"key": g.key, "rewards": g.rewards.tolist(), "counts": g.counts.tolist(), "tokens": [len(s) for s in g.seqs]} for g in groups]}) + "\n")
        total = sum(g.counts.sum() for g in groups)
        prefix_len = len(self.engine.pre_ids) + len(self.engine.post_ids)
        batches = pack(groups, [self.train_cache.frames(g.key) + prefix_len for g in groups], cfg)
        lr = cfg.lr * min(1.0, (self.update + 1) / cfg.warmup)
        for group in self.opt.param_groups:
            group["lr"] = lr
        old, log = {}, {}
        for step in range(cfg.steps_per_update):
            self.opt.zero_grad(set_to_none=True)
            loss_sum, clipped = 0.0, []
            for batch in batches:
                loss, frac = group_loss(self.engine, self.train_cache, batch, cfg, old, step == 0, total)
                loss.backward()
                loss_sum += loss.item()
                clipped.append(frac)
                del loss
                torch.mps.empty_cache()  # batches differ in shape; without this MPS keeps a pool per shape
            norm = torch.nn.utils.clip_grad_norm_(self.plist, cfg.grad_clip).item()
            log[f"f1_removed_{step}"] = self.optimizer_step()
            assert self.basis is None or log[f"f1_removed_{step}"] > 0, "F1 projection removed nothing"
            log[f"loss_{step}"], log[f"grad_norm_{step}"], log[f"clip_frac_{step}"] = loss_sum, norm, float(np.mean(clipped))
        self.update += 1
        torch.mps.empty_cache()  # MPS keeps freed blocks of every past shape; return them each update
        log.update(mps_gb=torch.mps.driver_allocated_memory() / 1e9)
        log.update(update=self.update, mean_reward=mean_reward, informative_groups=len(groups), clips_consumed=consumed,
                   distinct=float(np.mean([len(g.seqs) for g in groups])), grad_norm=log["grad_norm_0"], lr=lr,
                   sample_time=t_sample, wall_time=time.time() - t0)
        with open(self.out / "train_log.jsonl", "a") as f:
            f.write(json.dumps(log) + "\n")
        return log

    def run(self):
        if self.update == 0 and not (self.out / "probes_0.parquet").exists():
            if self.cfg.init_from:
                for name in ("probes_0.parquet", "eval_0.json", "greedy_0.json", "movement_ref.json"):
                    shutil.copy(Path(self.cfg.init_from) / name, self.out / name)
                self.save_state()
            else:
                self.checkpoint()
        while self.update < self.cfg.updates:
            log = self.train_update()
            if self.update % 10 == 0:
                print(f"[{self.cfg.name}] update {self.update} reward {log['mean_reward']:.4f} groups {log['informative_groups']} "
                      f"grad {log['grad_norm']:.3f} {log['wall_time']:.1f}s (sample {log['sample_time']:.1f}s)", flush=True)
            if self.update in self.cfg.ckpt_steps:
                self.checkpoint()
            elif self.update % self.cfg.resume_every == 0:
                self.save_state()
        (self.out / "DONE").write_text(str(time.time()))


if __name__ == "__main__":
    Trainer(Config.load(sys.argv[1])).run()
