"""Two descriptive forward-only checks recorded in docs/decisions.md (2026-11-19).

1. Objective gain of the clean-pool runs (objective.json, clip bootstrap).
2. Content-edit and native pairs: reward kernel against sharpening kernel, from sketches at theta_0.

Run: uv run python analysis/forward_checks.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from headroom import EXP, boot  # noqa: E402

from voicerl.measure import read_parquet  # noqa: E402
from voicerl.stats import spearman  # noqa: E402

PRED = Path("results/predictor")


def objective():
    for arm in ("rl", "sgd", "control-1step", "control-sgd", "rl-f1"):
        for run in sorted((EXP / arm).glob("seed*")):
            if (run / "objective.json").exists():
                o = json.loads((run / "objective.json").read_text())
                print(f"{arm}/{run.name}", {s: "%+.4f [%+.4f, %+.4f]" % boot(np.array(o[s]["reward"]) - np.array(o["0"]["reward"]))
                                            for s in ("10", "25", "50") if s in o})


def extra_pairs():
    for name in ("content", "native"):
        sketch = np.load(PRED / f"pg/sketch_{name}.npy")  # probe gradients at theta_0 do not depend on the pool
        ids = json.loads((PRED / f"pg/sketch_{name}_ids.json").read_text())
        for pool, arm, steps in (("noisy", "noisy-rl", (10, 25, 50, 100)), ("pg", "rl", (10, 25, 50))):
            dhat = sketch @ np.load(PRED / f"{pool}/sketch_directions.npy")[1]
            dent = sketch @ np.load(PRED / f"{pool}/sketch_sharpening.npy")[1]
            runs = sorted((EXP / arm).glob("seed*"))
            delta = lambda run, s: {r["probe_id"]: r["delta"] for r in read_parquet(run / f"{name}_{s}.parquet")}
            base = [delta(run, 0) for run in runs]
            for s in steps:
                D = np.stack([[delta(run, s)[i] - base[k][i] for i in ids] for k, run in enumerate(runs)])
                mean = D.mean(axis=0)
                print(f"{name} {arm} u{s}: mean drift {mean.mean():.2f}; rho D-hat {spearman(dhat, mean):.2f} ent {spearman(dent, mean):.2f}; "
                      f"per-seed gap {np.round([spearman(dhat, d) - spearman(dent, d) for d in D], 2).tolist()}; "
                      f"share > 0: D-hat {(dhat > 0).mean():.2f} ent {(dent > 0).mean():.2f} observed {(mean > 0).mean():.2f}")


if __name__ == "__main__":
    objective()
    extra_pairs()
