"""Frozen statistics of the protocol (docs/experiments.md section 0.5): bootstrap clustered by recording."""
from collections.abc import Callable

import numpy as np
from scipy.stats import rankdata

N_BOOT, BOOT_SEED = 10_000, 12345


def _cluster_draws(clusters: np.ndarray, n_boot: int, seed: int):
    ids, inverse = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(seed)
    return inverse, rng.integers(0, len(ids), size=(n_boot, len(ids))), len(ids)


def ratio_ci(numer: np.ndarray, denom: np.ndarray, clusters: np.ndarray, n_boot=N_BOOT, seed=BOOT_SEED):
    """Point estimate and 95% CI of sum(numer) / sum(denom), resampling whole clusters.

    Covers means (denom = 1), sign accuracy (numer = correct, denom = scored) and ratios of means.
    """
    inverse, draws, k = _cluster_draws(clusters, n_boot, seed)
    num = np.bincount(inverse, weights=numer, minlength=k)
    den = np.bincount(inverse, weights=denom, minlength=k)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = num[draws].sum(axis=1) / den[draws].sum(axis=1)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return float(numer.sum() / denom.sum()), float(lo), float(hi)


def mean_ci(values: np.ndarray, clusters: np.ndarray, **kw):
    return ratio_ci(np.asarray(values, dtype=float), np.ones(len(values)), clusters, **kw)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = rankdata(x), rankdata(y)
    sx, sy = rx.std(), ry.std()
    return float(((rx - rx.mean()) * (ry - ry.mean())).mean() / (sx * sy)) if sx > 0 and sy > 0 else float("nan")


def statistic_ci(stat: Callable[[np.ndarray], float], n: int, clusters: np.ndarray, n_boot=N_BOOT, seed=BOOT_SEED):
    """CI of any statistic of row indices (stat receives an index array), resampling whole clusters."""
    inverse, draws, k = _cluster_draws(clusters, n_boot, seed)
    members = [np.flatnonzero(inverse == c) for c in range(k)]
    boot = np.array([stat(np.concatenate([members[c] for c in d])) for d in draws])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return float(stat(np.arange(n))), float(lo), float(hi)


def hier_boot(matrix: np.ndarray, clusters: np.ndarray, stat: Callable[[np.ndarray], float] | None = None,
              n_boot=N_BOOT, seed=BOOT_SEED) -> np.ndarray:
    """Bootstrap distribution of a statistic of a [runs, probes] matrix, resampling runs and then
    whole clusters of probes. The default statistic is the grand mean. Runs are the unit of
    replication for arm-level claims, so their variance must enter the interval."""
    matrix = np.asarray(matrix, dtype=float)
    r = matrix.shape[0]
    inverse, draws, k = _cluster_draws(clusters, n_boot, seed)
    run_draws = np.random.default_rng(seed + 1).integers(0, r, size=(n_boot, r))
    if stat is None:
        sums = np.stack([np.bincount(inverse, weights=row, minlength=k) for row in matrix])  # [runs, clusters]
        sizes = np.bincount(inverse, minlength=k).astype(float)
        num = np.array([sums[rd][:, cd].sum() for rd, cd in zip(run_draws, draws)])
        return num / (r * sizes[draws].sum(axis=1))
    members = [np.flatnonzero(inverse == c) for c in range(k)]
    return np.array([stat(matrix[rd][:, np.concatenate([members[c] for c in cd])]) for rd, cd in zip(run_draws, draws)])


def summarize(point: float, boot: np.ndarray, null: float = 0.0) -> dict:
    """Point estimate, 95% percentile interval and a two-sided bootstrap p-value against `null`."""
    boot = boot[~np.isnan(boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    tail = min((boot <= null).mean(), (boot >= null).mean())
    return {"est": float(point), "lo": float(lo), "hi": float(hi), "p": float(max(2 * tail, 1 / len(boot)))}


def balanced_sign_accuracy(pred: np.ndarray, obs: np.ndarray) -> float:
    """Mean of the accuracies on probes that drifted up and on probes that drifted down, so a
    constant guess scores 0.5 however unbalanced the drift signs are. Zeros count as misses."""
    up, down = obs > 0, obs < 0
    if not up.any() or not down.any():
        return float("nan")
    return float(((pred[up] > 0).mean() + (pred[down] < 0).mean()) / 2)


def holm(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    """Holm step-down: which hypotheses are rejected at family-wise level alpha."""
    order = sorted(pvalues, key=pvalues.get)
    out, still = {}, True
    for rank, name in enumerate(order):
        still = still and pvalues[name] <= alpha / (len(order) - rank)
        out[name] = still
    return out


def demo():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(20), 50)
    effect = rng.normal(size=20)[clusters]  # cluster-level noise must widen the interval
    values = 0.3 + effect + rng.normal(size=1000)
    est, lo, hi = mean_ci(values, clusters)
    _, lo_iid, hi_iid = mean_ci(values, np.arange(1000))
    assert lo < est < hi and (hi - lo) > 2 * (hi_iid - lo_iid)
    covered = 0
    for s in range(200):
        r = np.random.default_rng(s)
        v = r.normal(size=20)[clusters] + r.normal(size=1000)
        _, lo, hi = mean_ci(v, clusters, n_boot=500, seed=s)
        covered += lo <= 0 <= hi
    assert 0.85 <= covered / 200 <= 0.99, covered  # cluster bootstrap with 20 clusters is mildly anti-conservative
    x = rng.normal(size=500)
    assert abs(spearman(x, x**3) - 1) < 1e-12 and abs(spearman(x, -x) + 1) < 1e-12
    s, lo, hi = statistic_ci(lambda i: spearman(x[i], (x + rng.normal(size=500))[i]), 500, np.arange(500) // 25, n_boot=300)
    assert lo < s < hi
    m = 0.2 + rng.normal(size=(3, 1))[:, [0] * 1000] * 0.3 + effect + rng.normal(size=(3, 1000))
    with_runs = summarize(m.mean(), hier_boot(m, clusters, n_boot=2000))
    fixed_runs = mean_ci(m.mean(axis=0), clusters, n_boot=2000)
    assert with_runs["hi"] - with_runs["lo"] > fixed_runs[2] - fixed_runs[1]  # run-to-run variance widens it
    assert balanced_sign_accuracy(np.ones(100), np.r_[np.ones(90), -np.ones(10)]) == 0.5
    assert balanced_sign_accuracy(np.r_[np.ones(90), -np.ones(10)], np.r_[np.ones(90), -np.ones(10)]) == 1.0
    assert holm({"a": 0.001, "b": 0.02, "c": 0.04, "d": 0.5}) == {"a": True, "b": False, "c": False, "d": False}
    assert holm({"a": 0.001, "b": 0.012, "c": 0.02, "d": 0.04}) == {"a": True, "b": True, "c": True, "d": True}
    print(f"stats ok (null coverage {covered / 200:.2f})")


if __name__ == "__main__":
    demo()
