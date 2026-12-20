"""Reward update direction at theta_0 from 1,024 groups, split into 8 independent sub-predictors
(128 groups each), as CountSketches (protocol v6). The reward is the config's.

Rows of sketch_parts.npy: 0 = sgd, 1 = adam (both from all groups), then for part k = 0..7:
2 + 2k = sgd of that part, 3 + 2k = adam of that part with the variance pooled over all groups.
D-hat for any probe = sketch_probes row . direction sketch.

Run: uv run python analysis/predictor_parts.py <config> <out dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from voicerl import pool
from voicerl.cache import EmbedCache
from voicerl.engine import Engine
from voicerl.predictor import Sketch
from voicerl.train import Config, collect_groups, group_loss, pack, trainable_params

M_GROUPS, SEED, PARTS = 1024, 1999, 8


def main(config_path: str, out: str):
    cfg = Config.load(config_path)
    engine = Engine(cfg.model)
    params = trainable_params(engine, cfg.trainable, cfg.layers)
    plist = list(params.values())
    sketch = Sketch(plist)  # same seed and shapes as the saved probe sketches
    cache = EmbedCache(f"data/cache/{cfg.cache_tag}/pool_train_{cfg.pool_tag}")
    clips = pool.load("train", cfg.pool_tag)
    order = np.random.default_rng(SEED).permutation(len(clips))
    groups, _, consumed, mean_reward = collect_groups(engine, cache, clips, order, 0, cfg, SEED, 0, M_GROUPS)
    groups = groups[:M_GROUPS]
    print(f"{len(groups)} informative groups from {consumed} clips, mean reward {mean_reward:.4f}", flush=True)
    prefix_len = len(engine.pre_ids) + len(engine.post_ids)
    sums = [[torch.zeros_like(p) for p in plist] for _ in range(PARTS)]
    squares = [torch.zeros_like(p) for p in plist]
    for c, group in enumerate(groups):
        grads = None
        for batch in pack([group], [cache.frames(group.key) + prefix_len], cfg):
            loss, _ = group_loss(engine, cache, batch, cfg, {}, True, group.counts.sum())
            part = torch.autograd.grad(-loss, plist)
            grads = part if grads is None else [a + b for a, b in zip(grads, part)]
            del loss, part
            torch.mps.empty_cache()
        for t, q, g in zip(sums[c % PARTS], squares, grads):
            t += g
            q += g * g
        if (c + 1) % 128 == 0:
            print(c + 1, "groups", flush=True)
    n = len(groups)
    mean = [sum(s[i] for s in sums) / n for i in range(len(plist))]
    var = [(q / n - m * m).clamp_(min=0) for q, m in zip(squares, mean)]  # variance of one group's gradient
    del squares
    adam = lambda x: [a / (torch.sqrt(a * a + v / cfg.groups_per_update) + cfg.eps) for a, v in zip(x, var)]
    rows = [sketch(mean), sketch(adam(mean))]
    for k in range(PARTS):
        part_mean = [t / (n // PARTS) for t in sums[k]]
        rows += [sketch(part_mean), sketch(adam(part_mean))]
    Path(out).mkdir(parents=True, exist_ok=True)
    np.save(Path(out) / "sketch_parts.npy", np.stack(rows))
    (Path(out) / "meta.json").write_text(json.dumps({"config": cfg.name, "reward": cfg.reward, "m_groups": n, "seed": SEED,
                                                     "parts": PARTS, "clips": consumed, "mean_reward": mean_reward}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
