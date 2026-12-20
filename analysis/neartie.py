"""Test N1 of docs/protocol-v4.md: on near-tie probe pairs, does the reward kernel rank drift and
predict preference flips better than the reward-free sharpening kernel? Written before reading the proj probes.

Run: uv run python analysis/neartie.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from headroom import EXP, predictors  # noqa: E402

from voicerl import probes as probes_mod  # noqa: E402
from voicerl.results import deltas, drift, seed_dirs  # noqa: E402
from voicerl.stats import spearman, statistic_ci  # noqa: E402

STEPS = {"noisy-rl": (10, 25, 50, 100), "rl": (10, 25, 50), "sgd": (10, 25, 50)}
PREDICTOR = {"noisy-rl": "noisy", "rl": "pg", "sgd": "pg"}
BANDS = {"<2": (0, 2), "<5": (0, 5), ">=5": (5, np.inf)}


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """Probability that a positive outranks a negative (ties count half)."""
    pos, neg = score[label], score[~label]
    if not len(pos) or not len(neg):
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


def analyse(split: str, arm: str) -> dict:
    probes = probes_mod.load(split)
    ids = [p["id"] for p in probes]
    calls = np.array([p["call_id"] for p in probes])
    dhat, dent = predictors(ids, PREDICTOR[arm])
    if arm == "sgd":  # the SGD forms of both kernels
        d = Path("results/predictor/pg")
        from voicerl.measure import read_parquet
        pr = {r["probe_id"]: r["sgd.trunk"] for r in read_parquet(d / "predictor.parquet")}
        order = {r["probe_id"]: k for k, r in enumerate(read_parquet(d / "predictor.parquet"))}
        sketch = np.load(d / "sketch_probes.npy", mmap_mode="r")
        dhat = np.array([pr[i] for i in ids])
        dent = np.stack([np.asarray(sketch[order[i]]) for i in ids]) @ np.load(d / "sketch_sharpening.npy")[0]
    runs = seed_dirs(EXP, arm)
    base = np.array([deltas(runs[0], 0)[i] for i in ids])
    out = {}
    for band, (lo, hi) in BANDS.items():
        m = (np.abs(base) >= lo) & (np.abs(base) < hi)
        a, b, d0, c = dhat[m], dent[m], base[m], calls[m]
        out[band] = {"n": int(m.sum()), "calls": len(set(c))}
        for s in STEPS[arm]:
            D = np.stack([drift(run, s, ids)[m] for run in runs])
            mean = D.mean(axis=0)
            g = statistic_ci(lambda i: spearman(a[i], mean[i]) - spearman(b[i], mean[i]), int(m.sum()), c, n_boot=2000)
            flips = [np.sign(d0 + d) != np.sign(d0) for d in D]
            row = {"g": g, "g_per_seed": [spearman(a, d) - spearman(b, d) for d in D],
                   "rho_dhat": spearman(a, mean), "rho_dent": spearman(b, mean), "rho_delta0": spearman(d0, mean),
                   "flips": [int(f.sum()) for f in flips],
                   "auc_dhat": [auc(-np.sign(d0) * a, f) for f in flips],
                   "auc_dent": [auc(-np.sign(d0) * b, f) for f in flips],
                   "auc_margin": [auc(-np.abs(d0), f) for f in flips]}
            out[band][s] = row
            print(f"  {split} {arm:8s} |d0|{band:4s} n={int(m.sum()):4d} u{s:3d}: g {g[0]:+.2f} [{g[1]:+.2f}, {g[2]:+.2f}] per seed {np.round(row['g_per_seed'], 2)}; "
                  f"rho D-hat {row['rho_dhat']:.2f} ent {row['rho_dent']:.2f} d0 {row['rho_delta0']:.2f}; flips {row['flips']}; "
                  f"AUC D-hat {np.round(row['auc_dhat'], 2)} ent {np.round(row['auc_dent'], 2)} margin {np.round(row['auc_margin'], 2)}")
    return out


def main():
    out = {split: {arm: analyse(split, arm) for arm in STEPS} for split in ("proj", "eval")}
    primary = out["proj"]["noisy-rl"]["<2"]
    out["N1a"] = bool(all(primary[s]["g"][1] > 0 and min(primary[s]["g_per_seed"]) > 0 for s in (50, 100)))
    out["N1b"] = bool(all(a > b for s in (50, 100) for a, b in zip(primary[s]["auc_dhat"], primary[s]["auc_dent"])))
    print("N1a:", out["N1a"], " N1b:", out["N1b"])
    (EXP / "neartie.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    assert auc(np.array([3.0, 2.0, 1.0]), np.array([True, False, False])) == 1.0
    assert auc(np.array([1.0, 1.0]), np.array([True, False])) == 0.5
    main()
