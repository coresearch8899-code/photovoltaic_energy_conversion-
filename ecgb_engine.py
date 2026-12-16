"""Vectorised window engine (revision).

For one transfer case (daily measured E and predicted P on the target) and one window length k, every
k-day calendar window with >= 60 % valid days gives a window ratio c_hat = E_w / P_w. Corrected scales:
    never      c = 1
    always     c = c_hat
    threshold  c = c_hat if |ln c_hat - m| > 2 sigma_k else 1
    shrink     ln c = m + w (ln c_hat - m),   w = tau2 / (tau2 + sigma_k^2)      (posterior mean)
    prior      c = exp(m)                                                        (no target data)
    seasonal   c = c_hat / s_src(window)   s_src = source's own in-sample seasonal ratio for the window's days
    shrink_cc  shrink, but c = c_hat when the window conflicts with the prior: |ln c_hat - m| > 2.576 sqrt(tau2 + sigma_k^2)
    thr067/thr1  c = c_hat if |ln c_hat - m| > r sigma_k (r = 0.6745 or 1), else 1  (operational threshold rules)
Errors are evaluated on
    rest       all valid target days outside the window (retrospective, as in the first version)
    forward    the valid days in the 365 days after the window (chronological; >= 180 valid days required)
"""
import numpy as np, pandas as pd

STRATS = ["never", "always", "threshold", "shrink", "prior", "seasonal", "shrink_cc", "thr067", "thr1"]


def month_profile(g_src):
    """ln of the source's own monthly ratio relative to its annual ratio (in-sample), by calendar month."""
    if g_src is None or not len(g_src):
        return None
    r_all = g_src.E.sum() / g_src.P.sum()
    mm = g_src.groupby(g_src.index.month)[["E", "P"]].sum()
    prof = np.log(mm.E / mm.P / r_all)
    return prof.reindex(range(1, 13)).fillna(0.0)


def evaluate(g, k, m, tau2, s2, prof=None, forward_days=365, forward_min=180):
    idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
    gg = g.reindex(idx)
    v = gg.E.notna().values.astype(float)
    E = np.nan_to_num(gg.E.values); P = np.nan_to_num(gg.P.values)
    lp = np.zeros(len(idx)) if prof is None else prof.reindex(idx.month).values
    c0 = lambda a: np.concatenate([[0.0], np.cumsum(a)])
    CE, CP, CV, CL = c0(E), c0(P), c0(v), c0(P * lp)
    n = len(idx) - k + 1
    if n <= 0:
        return pd.DataFrame()
    i = np.arange(n)
    Ew, Pw, Vw = CE[i + k] - CE[i], CP[i + k] - CP[i], CV[i + k] - CV[i]
    ok = (Vw >= 0.6 * k) & (Pw > 0) & (Ew > 0)
    Er, Pr = CE[-1] - Ew, CP[-1] - Pw
    ok &= (Er > 0) & (Pr > 0)
    j1 = np.minimum(i + k + forward_days, len(idx))
    Ef, Pf, Vf = CE[j1] - CE[i + k], CP[j1] - CP[i + k], CV[j1] - CV[i + k]
    fok = (Vf >= forward_min) & (Ef > 0) & (Pf > 0)
    lc = np.log(np.where(ok, Ew / np.where(Pw > 0, Pw, 1), 1.0))
    sd = np.sqrt(s2) if np.isfinite(s2) else 0.0
    w = tau2 / (tau2 + s2) if np.isfinite(s2) else 1.0
    s_win = np.where(Pw > 0, (CL[i + k] - CL[i]) / np.where(Pw > 0, Pw, 1), 0.0)  # P-weighted mean ln profile
    lnc = {"never": np.zeros(n), "always": lc,
           "threshold": np.where(np.abs(lc - m) > 2 * sd, lc, 0.0),
           "shrink": m + w * (lc - m), "prior": np.full(n, m),
           "seasonal": lc - s_win if prof is not None else np.full(n, np.nan),
           "shrink_cc": np.where(np.abs(lc - m) > 2.576 * np.sqrt(tau2 + (s2 if np.isfinite(s2) else 0.0)), lc, m + w * (lc - m)),
           "thr067": np.where(np.abs(lc - m) > 0.6745 * sd, lc, 0.0),
           "thr1": np.where(np.abs(lc - m) > 1.0 * sd, lc, 0.0)}
    out = pd.DataFrame({"start": idx[:n], "k": k, "ln_c_hat": lc, "w": w, "ok": ok, "fok": fok,
                        "theta_rest": np.log(np.where(ok, Er / np.where(Pr > 0, Pr, 1), 1.0)),
                        "theta_fwd": np.log(np.where(fok, Ef / np.where(Pf > 0, Pf, 1), 1.0)),
                        "offset": i})
    for s_, a in lnc.items():
        out[f"e_{s_}"] = np.exp(a) * Pr / np.where(Er > 0, Er, 1) - 1
        out[f"f_{s_}"] = np.where(fok, np.exp(a) * Pf / np.where(Ef > 0, Ef, 1) - 1, np.nan)
    return out[out.ok].drop(columns="ok")


def wmedian(x, wt):
    """Weighted median; averages the two middle values when the cumulative weight hits one half exactly
    (with integer bootstrap weights this is common; the earlier version returned the lower value, which biased
    bootstrap intervals of medians downwards for even or bimodal samples)."""
    o = np.argsort(x); xs, cw = x[o], np.cumsum(wt[o]); h = 0.5 * cw[-1]
    i = int(np.searchsorted(cw, h))
    if np.isclose(cw[i], h) and i + 1 < len(xs):
        j = i + 1
        while j < len(xs) and wt[o][j] == 0: j += 1
        return float(0.5 * (xs[i] + xs[min(j, len(xs) - 1)]))
    return float(xs[i])


def wquant(x, wt, q):
    o = np.argsort(x); cw = np.cumsum(wt[o]); return float(x[o][min(np.searchsorted(cw, q * cw[-1]), len(x) - 1)])


def logit_r50(x, y, wt=None):
    """Weighted logistic regression of y on x = ln(ratio); returns the ratio at P = 0.5 (exp(-b0/b1))."""
    from scipy.optimize import minimize
    wt = np.ones_like(x) if wt is None else wt
    f = lambda b: -np.sum(wt * (y * (b[0] + b[1] * x) - np.logaddexp(0, b[0] + b[1] * x)))
    b = minimize(f, [0.0, 1.0], method="BFGS").x
    return float(np.exp(-b[0] / b[1])) if b[1] > 1e-6 else np.nan, b


def stream(seed, *tag):
    """Independent, reproducible random stream for one bootstrap (R6): seeded by the base seed and a stable hash of the
    analysis tag (e.g. 'paired', 'core', 'L2', 14). Each interval therefore depends only on its own cases, not on which
    other levels were bootstrapped before it, so an open-only run reproduces every open-level interval exactly."""
    import zlib
    return np.random.default_rng([int(seed), zlib.crc32(repr(tuple(str(t) for t in tag)).encode("utf-8"))])


def unit_bootstrap_weights(src_units, tgt_units, rng, n_boot):
    """Two-way (source and target) unit-cluster bootstrap: resample the unit pool with replacement; a case's
    weight is mult(source unit) x mult(target unit), or mult(unit) when source and target are the same unit."""
    units = np.unique(np.concatenate([src_units, tgt_units]))
    pos = {u: i for i, u in enumerate(units)}
    si = np.array([pos[u] for u in src_units]); ti = np.array([pos[u] for u in tgt_units])
    same = si == ti
    for _ in range(n_boot):
        mult = rng.multinomial(len(units), np.ones(len(units)) / len(units)).astype(float)
        yield np.where(same, mult[ti], mult[si] * mult[ti])
