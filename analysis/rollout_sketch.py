"""Per-rollout gradient sketches at theta_0, so the SGD-form kernel of any reward comes from one set of rollouts.

For a fixed list of training clips (no reward decides which), 64 rollouts are sampled per clip as in training and
the gradient of log pi(rollout | clip) is CountSketched for every distinct rollout, in the sketch space of the
probe sketches. The policy-gradient direction of a reward is a weighted sum of these rows (voicerl.train.make_group
gives the weights), so a new reward costs a CPU pass over the stored texts instead of a GPU build.

Run: uv run python analysis/rollout_sketch.py build <config> <first clip> <last clip>   (resumable, one shard per 64 clips)
Use: kernel(reward_fn) -> [1 + PARTS, sketch dim]: row 0 from all clips, rows 1.. from the clips with index % PARTS == k.
"""
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path("results/predictor/rollouts")
SEED, SHARD, PARTS = 2027, 64, 8


def build(config_path: str, first: str, last: str):
    import torch

    from voicerl import pool
    from voicerl.cache import EmbedCache
    from voicerl.engine import Engine
    from voicerl.predictor import Sketch
    from voicerl.train import Config, horizon, rollout_uniforms, trainable_params

    cfg = Config.load(config_path)
    engine = Engine(cfg.model)
    plist = list(trainable_params(engine, cfg.trainable, cfg.layers).values())
    sketch = Sketch(plist)  # same seed and shapes as the probe sketches
    cache = EmbedCache(f"data/cache/{cfg.cache_tag}/pool_train_{cfg.pool_tag}")
    clips = pool.load("train", cfg.pool_tag)
    order = np.random.default_rng(SEED).permutation(len(clips))
    OUT.mkdir(parents=True, exist_ok=True)
    for start in range(int(first), int(last), SHARD):
        if (OUT / f"meta_{start:05d}.json").exists():
            continue
        rows, meta = [], []
        for pos in range(start, min(start + SHARD, int(last))):
            clip = clips[int(order[pos])]
            audio = cache.get(clip["id"])
            with torch.no_grad():
                rollouts = engine.sample(engine.prefix([audio]), rollout_uniforms(SEED, 0, pos, cfg.group_size)[None], cfg.temperature,
                                         np.array([horizon(engine, clip["ref"])]))[0]
            distinct: dict[tuple, int] = {}
            for seq in rollouts:
                distinct[tuple(seq)] = distinct.get(tuple(seq), 0) + 1
            logps = []
            for seq in distinct:
                lp = engine.seq_logprobs(engine.prefix([audio]), [[list(seq)]])[0, 0]
                rows.append(sketch(torch.autograd.grad(lp, plist)))
                logps.append(float(lp.detach()))
            torch.mps.empty_cache()
            meta.append({"pos": pos, "id": clip["id"], "ref": clip["ref"], "texts": [engine.decode(list(s)) for s in distinct],
                         "counts": list(distinct.values()), "logp": logps, "tokens": [len(s) for s in distinct]})
        np.save(OUT / f"sketch_{start:05d}.npy", np.stack(rows).astype(np.float32))
        (OUT / f"meta_{start:05d}.json").write_text(json.dumps(meta))  # written last: its presence marks the shard complete
        print(f"clips {start}-{start + len(meta) - 1}: {len(rows)} distinct rollouts", flush=True)


def shards():
    for f in sorted(OUT.glob("meta_*.json")):
        yield json.loads(f.read_text()), np.load(OUT / f.name.replace("meta", "sketch").replace(".json", ".npy"), mmap_mode="r")


def weights(values: np.ndarray, counts: np.ndarray) -> np.ndarray | None:
    """Per distinct rollout: its count times its advantage, as voicerl.train.make_group (leave-one-out baseline, divided
    by the group's standard deviation); None for a clip whose rollouts all have the same value."""
    n = counts.sum()
    mean = (counts * values).sum() / n
    std = np.sqrt((counts * (values - mean) ** 2).sum() / n)
    return None if std < 1e-9 else counts * (values - mean) * n / (n - 1) / std


def kernels(value_fns: dict, max_clips: int | None = None) -> tuple[dict, dict]:
    """name -> direction sketches of the expected policy-gradient step for value_fn(clip meta) -> value of each distinct
    rollout, in one pass over the store. The mean is over informative clips, as training uses informative groups only."""
    total = {n: None for n in value_fns}
    used = {n: np.zeros(1 + PARTS) for n in value_fns}
    seen = 0
    for meta, rows in shards():
        offset = 0
        for clip in meta:
            k = len(clip["counts"])
            if max_clips is None or clip["pos"] < max_clips:
                seen += 1
                block = np.asarray(rows[offset : offset + k])
                for name, fn in value_fns.items():
                    w = weights(np.asarray(fn(clip), float), np.asarray(clip["counts"], float))
                    if w is None:
                        continue
                    g = (w / sum(clip["counts"])) @ block
                    if total[name] is None:
                        total[name] = np.zeros((1 + PARTS, len(g)))
                    for row in (0, 1 + clip["pos"] % PARTS):
                        total[name][row] += g
                        used[name][row] += 1
            offset += k
        assert offset == len(rows), "meta and sketch rows of a shard disagree"
    return {n: total[n] / used[n][:, None] for n in value_fns}, {n: {"clips": seen, "informative": int(used[n][0])} for n in value_fns}


def kernel(value_fn, max_clips: int | None = None) -> tuple[np.ndarray, dict]:
    out, info = kernels({"k": value_fn}, max_clips)
    return out["k"], info["k"]


def reward_values(reward_fn):
    return lambda clip: [reward_fn(t, clip["ref"]) for t in clip["texts"]]


sharpening = lambda clip: clip["logp"]  # the reward-free direction: raise what is already likely


if __name__ == "__main__":
    w = weights(np.array([1.0, 0.0]), np.array([1.0, 3.0]))
    assert abs(w.sum()) < 1e-12 and w[0] > 0 and weights(np.ones(3), np.ones(3)) is None
    if sys.argv[1:2] == ["build"]:
        build(*sys.argv[2:])
