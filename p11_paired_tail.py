"""R3: paired site-cluster bootstrap of differences in the case-balanced tail (p90 of |e| over windows) between
strategies, core design (open L2-L4 with open priors; restricted L5 with the open L4 prior), rest-of-record evaluation.
In each resample the same site weights are applied to both strategies, so the interval is for the difference itself.
Input: work/r2_windows_core.parquet, work/r2_case_k_core.csv (from p09_r2.py). Output: tables/r3_paired_tail.csv
"""
import os
import numpy as np, pandas as pd
import ecgb_core as C
import ecgb_engine as EN

SEED = 20261213  # every bootstrap draws from EN.stream(SEED, "tail", level, k) (R6)
NB = 2000
PAIRS = [("always", "never"), ("shrink_cc", "never"), ("shrink_cc", "always"), ("shrink_cc", "shrink")]
W = pd.read_parquet(os.path.join(C.WORK, "r2_windows_core.parquet"),
                    columns=["case", "level", "k"] + [f"e_{s}" for s in ("never", "always", "shrink", "shrink_cc")])
CK = pd.read_csv(os.path.join(C.WORK, "r2_case_k_core.csv"))
out = []
for lev in ("L2", "L3", "L4", "L5"):
    for k in (3, 14, 60):
        c = CK[(CK.level == lev) & (CK.k == k)].reset_index(drop=True)
        w = W[(W.level == lev) & (W.k == k)]
        if not len(c):  # L5 is absent in open-only mode
            continue
        pos = pd.Series(np.arange(len(c)), index=c.case.values)
        ci = pos.loc[w.case.values].values                       # case index of each window
        bal = 1.0 / np.bincount(ci, minlength=len(c))[ci]          # case-balanced window weight
        E = {s: np.abs(w[f"e_{s}"].values) for s in ("never", "always", "shrink", "shrink_cc")}
        O = {s: np.argsort(v) for s, v in E.items()}

        def q90(s, cw):
            o = O[s]; cum = np.cumsum(cw[o]); return float(E[s][o][min(np.searchsorted(cum, 0.9 * cum[-1]), len(o) - 1)])
        base = {s: q90(s, bal) for s in E}
        BW = [wt for wt in EN.unit_bootstrap_weights(c.src_site.values, c.tgt_site.values, EN.stream(SEED, "tail", lev, k), NB) if wt.sum() > 0]
        boots = {s: np.array([q90(s, bal * wt[ci]) for wt in BW]) for s in E}
        for a, b in PAIRS:
            d = boots[a] - boots[b]
            out.append(dict(level=lev, k=k, cases=len(c), sites=len(set(c.src_site) | set(c.tgt_site)), a=a, b=b,
                            p90_a=base[a], p90_b=base[b], diff=base[a] - base[b], lo=np.quantile(d, 0.025), hi=np.quantile(d, 0.975),
                            share_boot_a_lower=float(np.mean(d < 0))))
        print(lev, k, "done", flush=True)
T = pd.DataFrame(out)
T.to_csv(os.path.join(C.TAB, "r3_paired_tail.csv"), index=False)
pd.set_option("display.width", 200)
print((T.assign(**{c: 100 * T[c] for c in ("p90_a", "p90_b", "diff", "lo", "hi")})).round(2).to_string(index=False))
