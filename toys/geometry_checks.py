"""Checks of the theory beyond docs/toy-checks (numpy only). Run: python toys/geometry_checks.py

1. Conservation criterion: K diag(pi) V_C^0 subset V_C  <=>  zero first-order within-class drift
   for every class-invariant reward (Theorem 1), on random instances.
2. Collapse rate: under tabular PG flow the within-class odds grow like t^(1/2) (the docs' conjecture).
3. Readout + Adam conserves odds only with ONE context; with several contexts it drifts.
4. Sampling measure and per-sample weights break conservation even for natural gradient:
   drift = eta * A_C * (w_a mu_a/pi_a - w_b mu_b/pi_b). Tempered sampling (T < 1) and
   length-normalised objectives are therefore reward-side symmetry breakers, separate from K.
5. Natural gradient with function approximation conserves only when the advantage is representable.
"""
import numpy as np


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def class_basis(classes):
    """Columns span V_C: one indicator per class."""
    ids = sorted(set(classes))
    return np.array([[1.0 if c == i else 0.0 for i in ids] for c in classes])


def check_criterion(rng):
    classes = [0, 0, 0, 1, 1, 2]
    n = len(classes)
    B = class_basis(classes)
    pi = softmax(rng.normal(size=n))
    proj_out = np.eye(n) - B @ np.linalg.pinv(B)  # removes the class-constant part

    def max_drift(K, trials=200):
        worst = 0.0
        for _ in range(trials):
            r = B @ rng.normal(size=B.shape[1])
            adv = r - pi @ r
            worst = max(worst, np.abs(proj_out @ (K @ (pi * adv))).max())
        return worst

    def criterion_gap(K):
        # V_C^0 = {B c : pi^T B c = 0}
        w = pi @ B
        null = np.linalg.svd(w[None])[2][1:].T
        return np.abs(proj_out @ K @ np.diag(pi) @ B @ null).max()

    k_good = np.diag(1 / pi) + B @ rng.normal(size=(B.shape[1], n))  # adds only class-constant output
    a = rng.normal(size=(n, n))
    k_bad = a @ a.T
    for name, K, conserved in (("diag(1/pi)+class-const", k_good, True), ("random PSD", k_bad, False)):
        gap, drift = criterion_gap(K), max_drift(K)
        print(f"1. {name:24s} criterion gap {gap:.2e}  worst drift {drift:.2e}")
        assert (gap < 1e-10) == conserved and (drift < 1e-10) == conserved
    assert max_drift(np.eye(n)) > 1e-3  # tabular SGD breaks it when pi is not uniform in class


def check_collapse_rate():
    z = np.log(np.array([0.6, 0.2, 0.2]))
    r = np.array([1.0, 1.0, 0.0])
    eta, ts, odds = 0.5, [], []
    for t in range(1, 2_000_001):
        p = softmax(z)
        z += eta * p * (r - p @ r)
        if t in (20_000, 200_000, 2_000_000):
            ts.append(t)
            odds.append(p[0] / p[1])
    slopes = np.diff(np.log(odds)) / np.diff(np.log(ts))
    print(f"2. odds {odds[0]:.0f}, {odds[1]:.0f}, {odds[2]:.0f}; log-log slopes {slopes.round(3)} (theory -> 0.5)")
    assert np.all(np.abs(slopes - 0.5) < 0.03)


def train_readout(n_ctx, opt, rng, steps=4000, d=16, lr=3e-3):
    """z(x) = W h(x) with frozen features. Returns mean |change of within-class log-odds|."""
    h = rng.normal(size=(n_ctx, d)) / np.sqrt(d)
    w = rng.normal(size=(3, d))
    r = np.array([1.0, 1.0, 0.0])
    m, v = np.zeros_like(w), np.zeros_like(w)

    def logodds():
        z = h @ w.T
        return z[:, 0] - z[:, 1]

    start = logodds()
    for t in range(1, steps + 1):
        p = softmax(h @ w.T)
        gz = p * (r[None] - (p @ r)[:, None])
        g = gz.T @ h / n_ctx
        if opt == "sgd":
            w += lr * 30 * g
        else:
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            w += lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-12)
    return np.abs(logodds() - start).mean()


def check_readout_adam():
    res = {}
    for n_ctx in (1, 2, 8):
        for opt in ("adam", "sgd"):
            res[n_ctx, opt] = np.mean([train_readout(n_ctx, opt, np.random.default_rng(s)) for s in range(5)])
        print(f"3. contexts {n_ctx}: mean |d log-odds|  adam {res[n_ctx, 'adam']:.4f}  sgd {res[n_ctx, 'sgd']:.4f}")
    assert res[1, "adam"] < 1e-6 and res[2, "adam"] > 1e-2 and res[8, "adam"] > 1e-2


def check_sampling_measure():
    pi = np.array([0.6, 0.2, 0.2])
    r = np.array([1.0, 1.0, 0.0])
    adv = r - pi @ r
    pair = np.array([1.0, -1.0, 0.0])
    k_npg = np.diag(1 / pi)
    for temp in (1.0, 0.8):
        mu = pi ** (1 / temp)
        mu /= mu.sum()
        drift = pair @ k_npg @ (mu * adv)
        closed = adv[0] * (mu[0] / pi[0] - mu[1] / pi[1])
        print(f"4. NPG, sampling T={temp}: drift {drift:+.4f} (closed form {closed:+.4f})")
        assert abs(drift - closed) < 1e-12 and (abs(drift) < 1e-12) == (temp == 1.0)
    lengths = np.array([12.0, 10.0, 10.0])  # the verbatim member is longer
    drift = pair @ k_npg @ (pi * adv / lengths)
    print(f"4. NPG, length-normalised weights: drift {drift:+.4f} (toward the shorter member when A > 0)")
    assert drift < 0


def check_npg_function_approx(rng):
    n, classes = 6, [0, 0, 0, 1, 1, 2]
    B = class_basis(classes)
    proj_out = np.eye(n) - B @ np.linalg.pinv(B)
    pi = softmax(rng.normal(size=n))
    r = B @ rng.normal(size=B.shape[1])
    adv = r - pi @ r
    fisher_z = np.diag(pi) - np.outer(pi, pi)
    out = {}
    for name, J in (("rich features", rng.normal(size=(n, 8))), ("2 features", rng.normal(size=(n, 2)))):
        K = J @ np.linalg.pinv(J.T @ fisher_z @ J) @ J.T
        out[name] = np.abs(proj_out @ K @ (pi * adv)).max()
        print(f"5. NPG with {name:13s}: within-class drift {out[name]:.2e}")
    assert out["rich features"] < 1e-8 < out["2 features"]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    check_criterion(rng)
    check_collapse_rate()
    check_readout_adam()
    check_sampling_measure()
    check_npg_function_approx(rng)
    print("all checks passed")
