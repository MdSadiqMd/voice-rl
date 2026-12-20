"""Reward and sharpening update directions at theta_0 from more groups and a new seed, with
independent half-sample estimates of both, as CountSketches (protocol v5, R1-R2).

D-hat for any probe = sketch_probes row . direction sketch, so no new probe pass is needed.
Rows of each saved array: sgd, adam, adam_a, adam_b.

Run: uv run python analysis/predictor_halves.py configs/e2/noisy-rl_s1.yaml results/predictor/noisy_m1024
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from voicerl import pool
from voicerl.cache import EmbedCache
from voicerl.engine import Engine
from voicerl.predictor import Sketch, directions, expected_gradient
from voicerl.train import Config, trainable_params

M_GROUPS, SEED = 1024, 1999
ROWS = ("sgd", "adam", "adam_a", "adam_b")


def main(config_path: str, out: str):
    cfg = Config.load(config_path)
    engine = Engine(cfg.model)
    params = trainable_params(engine, cfg.trainable, cfg.layers)
    sketch = Sketch(list(params.values()))  # same seed and shapes as the saved probe sketches
    cache = EmbedCache(f"data/cache/{cfg.cache_tag}/pool_train_{cfg.pool_tag}")
    clips = pool.load("train", cfg.pool_tag)
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, sharpening in (("reward", False), ("sharpening", True)):
        full, halves = expected_gradient(engine, cache, clips, cfg, params, M_GROUPS, sharpening, SEED)
        dirs = directions(full, halves, cfg)
        np.save(Path(out) / f"sketch_{name}.npy", np.stack([sketch(dirs[k]) for k in ROWS]))
        del full, halves, dirs
        torch.mps.empty_cache()
        print(name, "done", flush=True)
    (Path(out) / "meta.json").write_text(json.dumps({"config": cfg.name, "m_groups": M_GROUPS, "seed": SEED, "rows": ROWS}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
