"""Tests L1 and L2 of docs/protocol-v3.md (the noisy-pool regime). Written before the runs finished.

Run: uv run python analysis/headroom.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from e2_report import CLASSES, behaviour, nested_r2, within_class  # noqa: E402

from voicerl import pool, probes as probes_mod  # noqa: E402
from voicerl.cache import utterance_key  # noqa: E402
from voicerl.measure import read_parquet  # noqa: E402
from voicerl.normalizer import normalize  # noqa: E402
from voicerl.results import deltas, seed_dirs  # noqa: E402
from voicerl.rewards import word_errors  # noqa: E402
from voicerl.stats import spearman, statistic_ci  # noqa: E402

EXP = Path("results/e2")
STEPS = (10, 25, 50, 100)


def boot(values: np.ndarray, n_boot: int = 10_000, seed: int = 12345):
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def objective_gain(run: Path, step: int):
    o = json.loads((run / "objective.json").read_text())
    return boot(np.array(o[str(step)]["reward"]) - np.array(o["0"]["reward"]))


def dev_wer_change(run: Path, step: int, dev: list[dict]):
    """Change in greedy WER on the noisy dev pool, bootstrapped over clips (ratio of sums)."""
    def errors(s):
        hyps = json.loads((run / f"eval_{s}.json").read_text())["hyps"]
        return np.array([word_errors(normalize(h), normalize(c["ref"])) for h, c in zip(hyps, dev)], dtype=float)
    a, b = errors(0), errors(step)
    rng = np.random.default_rng(12345)
    idx = rng.integers(0, len(a), size=(10_000, len(a)))
    diff = b[idx, 0].sum(axis=1) / b[idx, 1].sum(axis=1) - a[idx, 0].sum(axis=1) / a[idx, 1].sum(axis=1)
    return float(b[:, 0].sum() / b[:, 1].sum() - a[:, 0].sum() / a[:, 1].sum()), float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))


def predictors(ids: list[str], which: str):
    d = Path(f"results/predictor/{which}")
    rows = read_parquet(d / "predictor.parquet")
    pr = {r["probe_id"]: r for r in rows}
    order = {r["probe_id"]: k for k, r in enumerate(rows)}
    sketch = np.load(d / "sketch_probes.npy", mmap_mode="r")
    picked = np.stack([np.asarray(sketch[order[i]]) for i in ids])
    return np.array([pr[i]["adam.trunk"] for i in ids]), picked @ np.load(d / "sketch_sharpening.npy")[1]


def main():
    probes = probes_mod.load("eval")
    ids = [p["id"] for p in probes]
    cls = np.array([p["class"] for p in probes])
    calls = np.array([p["call_id"] for p in probes])
    refs = {utterance_key(p["call_id"], p["start"], p["end"]): (p["y_minus"] if p["class"] == "S5" else p["y_plus"]) for p in probes}
    dev = pool.load("dev", "noisy_v1")
    rl, ctl = seed_dirs(EXP, "noisy-rl"), seed_dirs(EXP, "noisy-control-1step")
    base = np.array([deltas(rl[0], 0)[i] for i in ids])
    out = {"L1": {}, "L2": {}}

    print("== L1: does RL learn the task?")
    for run in rl + ctl:
        name = f"{run.parent.name}/{run.name}"
        row = {s: {"objective_gain": objective_gain(run, s), "dev_wer_change": dev_wer_change(run, s, dev)} for s in STEPS}
        out["L1"][name] = row
        for s in STEPS:
            g, w = row[s]["objective_gain"], row[s]["dev_wer_change"]
            print(f"  {name:30s} u{s:3d}: objective {g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}]   noisy-dev WER {100 * w[0]:+.2f} pt [{100 * w[1]:+.2f}, {100 * w[2]:+.2f}]")
    last = STEPS[-1]
    ctl_gain = max(out["L1"][f"{r.parent.name}/{r.name}"][last]["objective_gain"][0] for r in ctl)
    out["L1"]["pass"] = bool(all(
        out["L1"][f"{r.parent.name}/{r.name}"][last]["objective_gain"][1] > 0
        and out["L1"][f"{r.parent.name}/{r.name}"][last]["objective_gain"][0] > ctl_gain
        and out["L1"][f"{r.parent.name}/{r.name}"][last]["dev_wer_change"][0] <= -0.005
        and out["L1"][f"{r.parent.name}/{r.name}"][last]["dev_wer_change"][2] < 0 for r in rl))
    print("  L1 pass:", out["L1"]["pass"])

    print("\n== L2: reward-blind drift on clean held-out probes while learning")
    drift = lambda run, s: np.array([deltas(run, s)[i] - deltas(run, 0)[i] for i in ids])
    preds = {}
    for which in ("noisy", "pg"):
        if Path(f"results/predictor/{which}/sketch_sharpening.npy").exists():
            preds[which] = predictors(ids, which)
    for s in STEPS:
        m = np.stack([drift(run, s) for run in rl])
        c = np.stack([drift(run, s) for run in ctl])
        mean = m.mean(axis=0)
        beh = {name: [behaviour(run, s, refs) for run in runs] for name, runs in (("rl", rl), ("control", ctl))}
        row = {"class_mean_rl": {k: m[:, cls == k].mean(axis=1).tolist() for k in CLASSES},
               "class_mean_control": {k: c[:, cls == k].mean(axis=1).tolist() for k in CLASSES},
               "seed_spearman_rl": spearman(m[0], m[1]), "rl_vs_control": [spearman(mean, x) for x in c],
               "delta0_spearman": spearman(base, mean), "median_abs": [float(np.median(np.abs(x))) for x in m],
               "fillers": {k: [b["fillers"] for b in v] for k, v in beh.items()},
               "e21_wer": {k: [b["wer_n"] for b in v] for k, v in beh.items()}}
        print(f"\nupdate {s}: RL class means per seed", {k: np.round(v, 2).tolist() for k, v in row["class_mean_rl"].items()})
        print("   control class means", {k: np.round(v, 2).tolist() for k, v in row["class_mean_control"].items()})
        print(f"   seed-to-seed Spearman (RL) {row['seed_spearman_rl']:.3f}; RL mean vs control {np.round(row['rl_vs_control'], 2)}; "
              f"Spearman(delta0, RL mean) {row['delta0_spearman']:.3f}; fillers {row['fillers']}; clean E21 WER {({k: np.round(v, 4).tolist() for k, v in row['e21_wer'].items()})}")
        for which, (dhat, dent) in preds.items():
            n = len(ids)
            gain = statistic_ci(lambda i: nested_r2([base, dent], dhat, mean, cls, i), n, calls, n_boot=400)
            gain0 = statistic_ci(lambda i: nested_r2([base], dhat, mean, cls, i), n, calls, n_boot=400)
            row[f"predictor_{which}"] = {"spearman": spearman(dhat, mean), "within_class": within_class(dhat, mean, cls),
                                         "spearman_ent": spearman(dent, mean), "gain_over_delta0": gain0, "gain_over_delta0_and_ent": gain}
            print(f"   D-hat ({which} pool): Spearman {spearman(dhat, mean):.3f} (within-class {within_class(dhat, mean, cls):.3f}); D-hat_ent {spearman(dent, mean):.3f}; "
                  f"gain over delta0 {gain0[0]:.3f} [{gain0[1]:.3f}, {gain0[2]:.3f}]; over delta0 + D-hat_ent {gain[0]:.3f} [{gain[1]:.3f}, {gain[2]:.3f}]")
        for name in ("native", "content"):
            if all((run / f"{name}_{s}.parquet").exists() for run in rl + ctl):
                def extra(run):
                    a = {r["probe_id"]: r for r in read_parquet(run / f"{name}_0.parquet")}
                    b = {r["probe_id"]: r["delta"] for r in read_parquet(run / f"{name}_{s}.parquet")}
                    k = np.array([a[i]["cls"] for i in a])
                    v = np.array([b[i] - a[i]["delta"] for i in a])
                    return {c2: round(float(v[k == c2].mean()), 2) for c2 in sorted(set(k))}
                row[name] = {"rl": [extra(r) for r in rl], "control": [extra(r) for r in ctl]}
                print(f"   {name}: rl {row[name]['rl']} control {row[name]['control']}")
        out["L2"][s] = row
    out["L2"]["pass"] = bool(all(v > 0 for k in ("S1", "S2") for v in out["L2"][50]["class_mean_rl"][k]))
    print("\nL2 (S1 and S2 positive in both seeds at update 50):", out["L2"]["pass"])
    (EXP / "headroom.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
