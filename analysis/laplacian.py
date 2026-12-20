"""Diffusion predictor: what does isotropic parameter noise do to within-class log-odds?

When gradients are noise-dominated, Adam's steps are close to independent +-lr per coordinate.
T such steps change a function f(theta) on average by (T lr^2 / 2) tr(Hessian f): a drift set by
the Laplacian of the log-odds, not by the reward. It is estimated here before any training, with
forward passes only: perturb every trained weight by +-a times a random sign vector and average
the symmetric difference, which cancels the first-order term.

Run: uv run python analysis/laplacian.py configs/<reference>.yaml
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from voicerl import probes as probes_mod
from voicerl.cache import EmbedCache
from voicerl.engine import Engine
from voicerl.measure import measure_probes, write_parquet
from voicerl.stats import spearman
from voicerl.train import Config, trainable_params

PAIRS = 4
STEPS = (20, 100)  # optimizer steps whose accumulated noise the perturbation stands for (updates 10 and 50)
OUT = Path("results/predictor")


def main(config_path: str):
    cfg = Config.load(config_path)
    engine = Engine(cfg.model)
    plist = list(trainable_params(engine, cfg.trainable, cfg.layers).values())
    for p in plist:
        p.requires_grad_(False)
    cache = EmbedCache(f"data/cache/{cfg.cache_tag}/probes_asr")
    probes = probes_mod.load()

    one = np.array([r["delta"] for r in measure_probes(engine, cache, probes[:200], batch=1)])
    base_rows = measure_probes(engine, cache, probes, batch=8)
    base = np.array([r["delta"] for r in base_rows])
    print("batched vs unbatched max |delta difference|", float(np.abs(one - base[:200]).max()), flush=True)

    theta0 = [p.clone() for p in plist]
    gen = torch.Generator().manual_seed(0)
    out = {r["probe_id"]: {"probe_id": r["probe_id"], "cls": r["cls"]} for r in base_rows}
    for steps in STEPS:
        a = cfg.lr * steps**0.5
        acc = np.zeros(len(probes))
        halves = []
        for k in range(PAIRS):
            signs = [(torch.randint(0, 2, p.shape, generator=gen, dtype=torch.int8) * 2 - 1) for p in plist]
            pair = np.zeros(len(probes))
            for direction in (1, -1):
                with torch.no_grad():
                    for p, t, s in zip(plist, theta0, signs):
                        p.copy_(t + direction * a * s.to(p.device))
                pair += np.array([r["delta"] for r in measure_probes(engine, cache, probes, batch=8)]) - base
            halves.append(pair / 2)
            acc += pair / 2
            print(f"steps {steps} pair {k}: median |second-order change| {np.median(np.abs(pair / 2)):.3f}", flush=True)
        est = acc / PAIRS
        rel = spearman(np.mean(halves[::2], axis=0), np.mean(halves[1::2], axis=0))
        print(f"steps {steps}: split-half spearman {rel:.3f}; spearman with -delta_0 {spearman(est, -base):.3f}", flush=True)
        for r, v in zip(base_rows, est):
            out[r["probe_id"]][f"diffusion_{steps}"] = float(v)
    with torch.no_grad():
        for p, t in zip(plist, theta0):
            p.copy_(t)
    write_parquet(list(out.values()), OUT / "diffusion.parquet")


if __name__ == "__main__":
    main(sys.argv[1])
