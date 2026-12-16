"""Summary tables from work/cases.csv and work/windows.csv.gz.

Table 2  zero-shot error and its structure by level
Table 3  recalibration strategies by level and window length (case-balanced), with cluster-bootstrap CIs (targets)
Table 4  N2 thermal-to-energy propagation by level
Also: work/decision_map.csv (per case: scale error, seasonal SD, best strategy at k = 14 d).
Robustness: every table is also written without the flagged units (1278, 1239).
"""
import os
import numpy as np, pandas as pd
import ecgb_core as C

CS = pd.read_csv(os.path.join(C.WORK, "cases.csv"))
WW = pd.read_csv(os.path.join(C.WORK, "windows.csv.gz"))
LEV = ["L1", "L2", "L3", "L4", "L5"]
NAMES = {"L1": "Laboratory to field (module)", "L2": "Same unit, next year", "L3": "Same hardware, other climate",
         "L4": "Across systems", "L5": "Temperate to tropical rooftop"}
STR = ["never", "always", "threshold", "shrink"]
rng = np.random.default_rng(1)


def t2(cs):
    rows = []
    for L in LEV:
        c = cs[cs.level == L]
        if not len(c): continue
        a = c.e0.abs()
        rows.append(dict(level=L, name=NAMES[L], cases=len(c), targets=c.tgt.nunique(), median_abs_e0=a.median(), q25=a.quantile(.25),
                         q75=a.quantile(.75), max_abs_e0=a.max(), median_abs_scale=np.abs(np.exp(c.ln_true_scale) - 1).median(),
                         median_seasonal_sd=c.seasonal_sd.median(), median_tm_rmse=c.tm_rmse.median() if "tm_rmse" in c else np.nan))
    return pd.DataFrame(rows)


def per_case(ww):
    """Median |error| over windows for each case, strategy, k."""
    g = ww.groupby(["case", "level", "k"])
    return g[[f"e_{s}" for s in STR]].agg(lambda x: np.median(np.abs(x))).reset_index()


def t3(ww, cs):
    pc = per_case(ww)
    tgt = cs.set_index("case").tgt
    pc["tgt"] = pc.case.map(tgt)
    rows = []
    for L in LEV:
        for k in sorted(pc.k.unique()):
            p = pc[(pc.level == L) & (pc.k == k)]
            if not len(p): continue
            w = ww[(ww.level == L) & (ww.k == k)]
            r = dict(level=L, k_days=k, cases=len(p))
            for s in STR:
                r[f"{s}_median"] = p[f"e_{s}"].median()
                # case-balanced p90: weight each window by 1 / (windows in its case)
                ws = w.groupby("case")[f"e_{s}"].transform("size")
                v = np.abs(w[f"e_{s}"].values); wt = 1 / ws.values
                o = np.argsort(v); cw = np.cumsum(wt[o]) / wt.sum()
                r[f"{s}_p90"] = float(v[o][np.searchsorted(cw, 0.9)])
                # cluster bootstrap over targets for the median
                targets = p.tgt.unique()
                bs = []
                for _ in range(300):
                    pick = rng.choice(targets, len(targets), replace=True)
                    bs.append(pd.concat([p[p.tgt == t_] for t_ in pick])[f"e_{s}"].median())
                r[f"{s}_lo"], r[f"{s}_hi"] = np.quantile(bs, [.025, .975])
            r["shrink_beats_never"] = float((p.e_shrink <= p.e_never + 1e-12).mean())
            r["shrink_beats_always"] = float((p.e_shrink <= p.e_always + 1e-12).mean())
            r["always_beats_never"] = float((p.e_always <= p.e_never + 1e-12).mean())
            rows.append(r)
    return pd.DataFrame(rows)


PRM = pd.read_csv(os.path.join(C.WORK, "params_full_record.csv"), index_col=0)
PRM.index = PRM.index.astype(str)
# Targets whose own gamma sits at the bound 0 (CRH 9002/9003, PVDAQ 1278): the model-swap e_th is 0 by construction
# and therefore not identified. For those, the N2 estimate uses the SOURCE gamma: e_th_src = gamma_src * dT_w.
CS["gamma_src"] = CS.src.astype(str).str.split(":").str[0].map(PRM.gamma)
CS["e_th_src"] = CS.gamma_src * CS.dT_w
CS["e_th_identified"] = CS.gamma_tgt < -1e-4


def t4(cs):
    rows = []
    for L in LEV:
        c = cs[(cs.level == L) & cs.e_th.notna()]
        if not len(c): continue
        ci = c[c.e_th_identified] if L != "L1" else c
        if not len(ci):  # target gamma not identified: report the source-gamma estimate instead
            r = dict(level=L, cases=len(c), identified=0, median_abs_e_th=np.nan, p90_abs_e_th=np.nan,
                     median_abs_e_th_src=c.e_th_src.abs().median(), p90_abs_e_th_src=c.e_th_src.abs().quantile(.9),
                     median_share_of_e0=(c.e_th_src.abs() / c.e0.abs().clip(lower=1e-4)).median(), median_abs_dT_w=c.dT_w.abs().median())
            rows.append(r); continue
        c = ci
        r = dict(level=L, cases=len(c), identified=len(c), median_abs_e_th=c.e_th.abs().median(), p90_abs_e_th=c.e_th.abs().quantile(.9),
                 median_share_of_e0=(c.e_th.abs() / c.e0.abs().clip(lower=1e-4)).median())
        cc = c[c.gamma_tgt < -1e-4] if "gamma_tgt" in c else c.iloc[0:0]
        if len(cc) > 2:
            err = cc.e_th_hat - cc.e_th
            r.update(law_cases=len(cc), law_r2=1 - np.sum(err ** 2) / np.sum((cc.e_th - cc.e_th.mean()) ** 2), law_max_abs_err=err.abs().max(),
                     median_abs_dT_w=cc.dT_w.abs().median())
        rows.append(r)
    return pd.DataFrame(rows)


for tag, cs in (("", CS), ("_noflag", CS[~CS.flagged])):
    ww = WW[WW.case.isin(cs.case)]
    t2(cs).to_csv(os.path.join(C.TAB, f"table2_zero_shot{tag}.csv"), index=False)
    t3(ww, cs).to_csv(os.path.join(C.TAB, f"table3_strategies{tag}.csv"), index=False)
    t4(cs).to_csv(os.path.join(C.TAB, f"table4_n2{tag}.csv"), index=False)

# decision map at k = 14 d
pc = per_case(WW[WW.k == 14])
dm = CS.merge(pc, on=["case", "level"])
dm["abs_scale"] = np.abs(dm.ln_true_scale)
dm["best"] = dm[[f"e_{s}" for s in ("never", "always")]].idxmin(axis=1).str[2:]
dm["sigma14"] = np.sqrt(dm.sig2_k14)
dm["ratio"] = dm.abs_scale / dm.sigma14
dm["recal_wins"] = dm.e_always < dm.e_never
dm.to_csv(os.path.join(C.WORK, "decision_map.csv"), index=False)

# Table 5: empirical decision boundary -- share of cases where 14-d recalibration beats direct use,
# by ratio of true scale error to the source's seasonal window SD; logistic fit gives the 50 % crossing.
from scipy.optimize import minimize
bins = [0, 0.25, 0.5, 1, 2, 4, np.inf]
t5 = dm.groupby(pd.cut(dm.ratio, bins), observed=False).recal_wins.agg(["mean", "size"]).reset_index()
t5.columns = ["ratio_bin", "share_recal_wins", "cases"]
x, y = np.log(dm.ratio.clip(1e-3)), dm.recal_wins.astype(float).values
nll = lambda b: -np.sum(y * (b[0] + b[1] * x) - np.log1p(np.exp(b[0] + b[1] * x)))
b = minimize(nll, [0, 1]).x
r50 = float(np.exp(-b[0] / b[1]))
boot = []
for _ in range(500):
    i = rng.integers(0, len(x), len(x)); xb, yb = x[i], y[i]
    bb = minimize(lambda q: -np.sum(yb * (q[0] + q[1] * xb) - np.log1p(np.exp(q[0] + q[1] * xb))), b).x
    boot.append(np.exp(-bb[0] / bb[1]))
t5["logit_ratio50"] = r50; t5["logit_ratio50_lo"], t5["logit_ratio50_hi"] = np.quantile(boot, [.025, .975])
t5.to_csv(os.path.join(C.TAB, "table5_decision_boundary.csv"), index=False)
print(t5.round(3).to_string(index=False))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(pd.read_csv(os.path.join(C.TAB, "table2_zero_shot.csv")).round(4).to_string(index=False))
T3 = pd.read_csv(os.path.join(C.TAB, "table3_strategies.csv"))
print(T3[["level", "k_days", "cases"] + [f"{s}_median" for s in STR] + [f"{s}_p90" for s in STR] + ["shrink_beats_never", "shrink_beats_always", "always_beats_never"]].round(4).to_string(index=False))
print(pd.read_csv(os.path.join(C.TAB, "table4_n2.csv")).round(4).to_string(index=False))
print(dm.groupby(["level", "best"]).size().unstack(fill_value=0))
