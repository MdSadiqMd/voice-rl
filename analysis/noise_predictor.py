"""Before-training prediction of the reward-independent drift, from real zero-signal steps.

From theta_0, take K independent updates with shuffled advantages (zero expected update, the
optimizer's real noise). For each update u measure delta at theta_0 + u and theta_0 - u: the mean
of the two changes cancels the first-order term and leaves the second-order drift that noise of
this shape produces. Averaged over K updates it predicts the direction in which a zero-signal run
moves each probe. (Isotropic sign noise does not: see results/predictor/diffusion.parquet.)

Run: uv run python analysis/noise_predictor.py configs/e2/control_s1.yaml
     uv run python analysis/noise_predictor.py configs/e2/noisy-control-1step_s1.yaml  (writes results/predictor/noisy)
"""
import sys
from pathlib import Path

import numpy as np
import torch

from voicerl import probes as probes_mod
from voicerl.measure import measure_probes, write_parquet
from voicerl.stats import spearman
from voicerl.train import Config, Trainer

K = 8
OUT = Path("results/predictor")


def main(config_path: str):
    cfg = Config.load(config_path)
    assert cfg.control == "shuffle"
    out = OUT if cfg.pool_tag == "v1" else OUT / cfg.pool_tag.split("_")[0]
    # late stretches of the data order; on the noisy pool the first one overlaps what 100-update seed-1 runs reach
    start = 5000 if cfg.pool_tag == "v1" else 2400
    cfg.out, cfg.warmup, cfg.init_from = str(OUT / f"scratch_noise_{cfg.pool_tag}"), 1, cfg.init_from or "results/e2/rl/seed1"
    trainer = Trainer(cfg)
    probes = probes_mod.load()
    theta0 = [p.detach().clone() for p in trainer.plist]
    opt0 = trainer.opt.state_dict()
    measure = lambda: np.array([r["delta"] for r in measure_probes(trainer.engine, trainer.probe_cache, probes, cfg.probe_batch)])
    base = measure()
    second, first = [], []
    for k in range(K):
        trainer.update, trainer.pos = 0, start + k * 200
        trainer.cfg.seed = 900 + k
        trainer.train_update()
        step = [p.detach() - t for p, t in zip(trainer.plist, theta0)]
        plus = measure() - base
        with torch.no_grad():
            for p, t, u in zip(trainer.plist, theta0, step):
                p.copy_(t - u)
        minus = measure() - base
        with torch.no_grad():
            for p, t in zip(trainer.plist, theta0):
                p.copy_(t)
        trainer.opt.load_state_dict(opt0)
        second.append((plus + minus) / 2)
        first.append((plus - minus) / 2)
        print(k, f"median |first-order| {np.median(np.abs(first[-1])):.3f}  median |second-order| {np.median(np.abs(second[-1])):.3f}", flush=True)
    second, first = np.stack(second), np.stack(first)
    est = second.mean(axis=0)
    print("split-half spearman of the second-order estimate:", spearman(second[::2].mean(0), second[1::2].mean(0)))
    print("spearman with -delta_0:", spearman(est, -base))
    np.save(out / "noise_second.npy", second)
    np.save(out / "noise_first.npy", first)
    write_parquet([{"probe_id": p["id"], "cls": p["class"], "noise_hat": float(v)} for p, v in zip(probes, est)], out / "noise.parquet")


if __name__ == "__main__":
    main(sys.argv[1])
