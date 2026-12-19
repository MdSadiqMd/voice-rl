"""The kernel predictor D-hat: first-order within-class drift, computed before any training.

D-hat(x) = < grad_theta delta(x), P g >, with g the expected policy-gradient direction at theta_0
estimated from M rollout groups drawn with the predictor's own seed (its rollouts are its own; on the
noisy pool about 60% of its clips are also training clips of each run), and P the optimizer's preconditioner:
  sgd   P = I
  adam  P = diag(1 / (sqrt(v) + eps)), v = E[batch gradient^2] = g^2 + Var(group gradient) / groups per update,
        which is what Adam's second moment tracks while the weights have barely moved.
One pass over the probes gives D-hat for every arm, because P is coordinate-wise: the trunk and
head parts of the update add, and "full" = "trunk" + "head".

Run: uv run python -m voicerl.predictor configs/<reference run>.yaml <out dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from voicerl import pool, probes
from voicerl.cache import EmbedCache
from voicerl.engine import Engine
from voicerl.measure import group_by_utterance, write_parquet
from voicerl.train import Config, collect_groups, group_loss, pack, trainable_params

PREDICTOR_SEED = 999
M_GROUPS = 256
SKETCH_DIM = 1 << 17


class Sketch:
    """CountSketch of trunk-parameter vectors: each coordinate gets a random sign and a random bucket.

    Inner products are preserved without bias, with error about |a||b| / sqrt(k), so the Gram
    matrix of probe gradients (and of the update directions) fits in memory. Buckets must be
    random per coordinate: LLM gradients are column-aligned, and a regular i mod k assignment
    piles a whole column into a few buckets."""

    def __init__(self, plist, seed: int = 0):
        gen = torch.Generator().manual_seed(seed)
        self.signs = [(torch.randint(0, 2, p.shape, generator=gen, dtype=torch.int8) * 2 - 1).to(p.device) for p in plist]
        self.buckets = [torch.randint(0, SKETCH_DIM, (p.numel(),), generator=gen, dtype=torch.int32).to(p.device) for p in plist]

    def __call__(self, vectors) -> np.ndarray:
        out = torch.zeros(SKETCH_DIM, device=vectors[0].device)
        for v, s, b in zip(vectors, self.signs, self.buckets):
            out.index_add_(0, b, (v * s).flatten().float())
        return out.cpu().numpy()


def group_key(name: str) -> str:
    if name == "lm_head.weight":
        return "head"
    layer = int(name.split(".")[1])
    return f"{layer:02d}.{'attn' if 'self_attn' in name else 'mlp' if 'mlp' in name else 'norm'}"


def sharpening_weights(engine, cache, group):
    """Replace a group's advantages by centred log-probabilities: the gradient of minus the entropy
    of the rollout distribution, i.e. sharpening that uses no reward at all."""
    with torch.no_grad():
        logp = engine.seq_logprobs(engine.prefix([cache.get(group.key)]), [group.seqs])[0].cpu().numpy().astype(np.float64)
    n = group.counts.sum()
    centred = logp - (group.counts * logp).sum() / n
    centred /= np.sqrt((group.counts * centred**2).sum() / n) + 1e-12
    group.adv, group.weight = centred, group.counts * centred
    return group


def expected_gradient(engine, cache, clips, cfg: Config, params: dict, m_groups: int = M_GROUPS, sharpening: bool = False,
                      seed: int = PREDICTOR_SEED):
    """((mean, group variance) over all chunks, the same for each half) of the objective's gradient (ascent)."""
    order = np.random.default_rng(seed).permutation(len(clips))
    groups, *_ = collect_groups(engine, cache, clips, order, 0, cfg, seed, 0, m_groups)
    if sharpening:
        groups = [sharpening_weights(engine, cache, g) for g in groups]
    plist = list(params.values())
    prefix_len = len(engine.pre_ids) + len(engine.post_ids)
    # separate first and second moments for even and odd groups, so the two halves are independent
    sums = [[torch.zeros_like(p) for p in plist] for _ in range(2)]
    squares = [[torch.zeros_like(p) for p in plist] for _ in range(2)]
    for c, group in enumerate(groups):
        grads = None
        for batch in pack([group], [cache.frames(group.key) + prefix_len], cfg):
            loss, _ = group_loss(engine, cache, batch, cfg, {}, True, group.counts.sum())
            part = torch.autograd.grad(-loss, plist)
            grads = part if grads is None else [a + b for a, b in zip(grads, part)]
            del loss, part
            torch.mps.empty_cache()
        for t, q, g in zip(sums[c % 2], squares[c % 2], grads):
            t += g
            q += g * g
    counts = [(len(groups) + 1) // 2, len(groups) // 2]

    def moments(total, square, n):
        mean = [t / n for t in total]
        return mean, [(q / n - m * m).clamp_(min=0) for q, m in zip(square, mean)]  # variance of one group's gradient

    halves = [moments(sums[h], squares[h], counts[h]) for h in range(2)]
    full = moments([a + b for a, b in zip(*sums)], [a + b for a, b in zip(*squares)], len(groups))
    return full, halves


def directions(full, halves, cfg: Config):
    """Update directions per optimizer: full estimate and two independent half-sample estimates."""
    def adam(mean, var):
        return [x / (torch.sqrt(x * x + v / cfg.groups_per_update) + cfg.eps) for x, v in zip(mean, var)]

    return {"sgd": full[0], "adam": adam(*full), "sgd_a": halves[0][0], "sgd_b": halves[1][0],
            "adam_a": adam(*halves[0]), "adam_b": adam(*halves[1])}


def predict(cfg: Config, out: str):
    engine = Engine(cfg.model)
    params = trainable_params(engine, cfg.trainable, cfg.layers)
    names, plist = list(params), list(params.values())
    clips = pool.load("train", cfg.pool_tag)
    full, halves = expected_gradient(engine, EmbedCache(f"data/cache/{cfg.cache_tag}/pool_train_{cfg.pool_tag}"), clips, cfg, params)
    dirs = directions(full, halves, cfg)
    del full, halves
    groups = sorted({group_key(n) for n in names})
    col = torch.tensor([groups.index(group_key(n)) for n in names])
    cache = EmbedCache(f"data/cache/{cfg.cache_tag}/probes_asr")
    trunk = [i for i, n in enumerate(names) if n != "lm_head.weight"]
    sketch = Sketch([plist[i] for i in trunk])
    Path(out).mkdir(parents=True, exist_ok=True)
    np.save(Path(out) / "sketch_directions.npy", np.stack([sketch([dirs[k][i] for i in trunk]) for k in ("sgd", "adam")]))
    rows, sketches = [], []
    for key, group in group_by_utterance(probes.load()).items():
        audio = cache.get(key)
        for p in group:
            seqs = [[engine.encode_text(p["y_plus"]), engine.encode_text(p["y_minus"])]]
            lp = engine.seq_logprobs(engine.prefix([audio]), seqs)[0]
            grads = torch.autograd.grad(lp[0] - lp[1], plist)
            row = {"probe_id": p["id"], "cls": p["class"]}
            for name, direction in dirs.items():
                dots = torch.stack([(g * d).sum() for g, d in zip(grads, direction)]).cpu()
                by_group = torch.zeros(len(groups)).index_add_(0, col, dots)
                if name in ("sgd", "adam"):
                    row.update({f"{name}.{g}": v for g, v in zip(groups, by_group.tolist())})
                head = by_group[groups.index("head")].item() if "head" in groups else 0.0
                row[f"{name}.trunk"] = by_group.sum().item() - head
                row[f"{name}.head_total"] = head
            row["grad_norm"] = float(torch.sqrt(sum((g * g).sum() for g in grads)))
            rows.append(row)
            sketches.append(sketch([grads[i] for i in trunk]))
            del grads, lp
        torch.mps.empty_cache()
        if len(rows) % 200 < len(group):
            print(len(rows), "probes predicted", flush=True)
    write_parquet(rows, Path(out) / "predictor.parquet")
    np.save(Path(out) / "sketch_probes.npy", np.stack(sketches))  # row order = predictor.parquet
    (Path(out) / "predictor_meta.json").write_text(json.dumps({"config": cfg.name, "m_groups": M_GROUPS, "seed": PREDICTOR_SEED}))


def sharpening_directions(cfg: Config, out: str):
    """Sketches of the reward-free sharpening directions; dot them with sketch_probes.npy for D-hat_ent."""
    engine = Engine(cfg.model)
    params = trainable_params(engine, cfg.trainable, cfg.layers)
    plist = list(params.values())
    cache = EmbedCache(f"data/cache/{cfg.cache_tag}/pool_train_{cfg.pool_tag}")
    full, halves = expected_gradient(engine, cache, pool.load("train", cfg.pool_tag), cfg, params, sharpening=True)
    dirs = directions(full, halves, cfg)
    sketch = Sketch(plist)
    np.save(Path(out) / "sketch_sharpening.npy", np.stack([sketch(dirs[k]) for k in ("sgd", "adam")]))


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[3] == "sharpening":
        sharpening_directions(Config.load(sys.argv[1]), sys.argv[2])
    else:
        predict(Config.load(sys.argv[1]), sys.argv[2])
