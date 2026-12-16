"""Revision analyses on the existing cases (no new fits of the transfer cases themselves).

R1  stricter priors: leave-source-and-target-out (LSTO) within a level; L5 prior taken from L4 (open data, other sites)
R2  new baselines: prior-only and seasonal (source seasonal profile)
R3  chronological (forward) evaluation next to the retrospective (rest-of-record) evaluation
R4  non-overlapping windows
R5  two-way unit-cluster bootstrap (2000) for level medians and decision boundaries
R6  operational decision boundary on the pre-deployment ratio tau / sigma_k, next to the oracle boundary on |ln c| / sigma_k,
    for every window length and data subset
R7  posterior risk of the shrinkage estimate: predicted vs observed exceedance of an error tolerance; minimum window k*
Outputs: tables/rev_*.csv, work/rev_case_k.csv, work/rev_windows.parquet
"""
import os, time
import numpy as np, pandas as pd
from scipy.stats import norm
import ecgb_core as C
import ecgb_engine as EN

t0 = time.time()
KS = [3, 7, 14, 30, 60]
NB = 2000
rng = np.random.default_rng(20261211)
CS = pd.read_csv(os.path.join(C.WORK, "cases.csv"))
DT = pd.read_csv(os.path.join(C.WORK, "daily_case_tables.csv.gz"), parse_dates=["day"]).set_index("day")
CS["src_unit"] = CS.src.astype(str).str.split(":").str[0]
CS["tgt_unit"] = CS.tgt.astype(str)

# ---------------------------------------------------------------- source seasonal profiles (in-sample, source only)
PROF = {}
for s in C.PVDAQ_MAIN + C.CRH:
    h = C.load(s)
    P = C.fit(h)
    PROF[str(s)] = EN.month_profile(C.daily(h, C.predict(P, h)))
    if s in C.PVDAQ_MAIN + C.CRH:  # L2 sources: year A and year B fits
        d0 = h.day.min()
        a = h[h.day < d0 + pd.Timedelta(days=365)]
        b = h[(h.day >= d0 + pd.Timedelta(days=365)) & (h.day < d0 + pd.Timedelta(days=730))]
        for tag, hh in (("A->B", a), ("B->A", b)):
            if hh.day.nunique() >= 200:
                Ps = C.fit(hh); PROF[f"{s}:{tag}"] = EN.month_profile(C.daily(hh, C.predict(Ps, hh)))
print("profiles", len(PROF), "%.0f s" % (time.time() - t0), flush=True)


# ---------------------------------------------------------------- priors
def prior(r, scheme):
    if r.level == "L1":
        return 0.0, r.tau_lab ** 2
    if scheme == "loto":
        o = CS[(CS.level == r.level) & (CS.tgt_unit != r.tgt_unit)]
    elif r.level == "L5":  # independent of the tropical site: fleet experience from L4 only
        o = CS[CS.level == "L4"]
    else:
        bad = {r.src_unit, r.tgt_unit}
        o = CS[(CS.level == r.level) & ~CS.tgt_unit.isin(bad) & ~CS.src_unit.isin(bad)]
    return float(o.ln_true_scale.mean()), float(o.ln_true_scale.var())


# ---------------------------------------------------------------- windows
rows, WIN = [], []
for _, r in CS.iterrows():
    g = DT[DT.case == r.case][["E", "P"]]
    prof = PROF.get(str(r.src)) if r.level == "L2" else PROF.get(r.src_unit)
    for scheme in ("lsto", "loto"):
        m, tau2 = prior(r, scheme)
        for k in KS:
            s2 = r[f"sig2_k{k}"]
            w = EN.evaluate(g, k, m, tau2, s2, prof if scheme == "lsto" else None)
            if not len(w): continue
            vpost = tau2 * s2 / (tau2 + s2)
            row = dict(case=r.case, level=r.level, src_unit=r.src_unit, tgt_unit=r.tgt_unit, flagged=r.flagged, scheme=scheme,
                       k=k, m=m, tau2=tau2, s2=s2, w=tau2 / (tau2 + s2), vpost=vpost, abs_lnc=abs(r.ln_true_scale),
                       n_win=len(w), n_fwd=int(w.fok.sum()))
            for s_ in EN.STRATS:
                row[f"med_{s_}"] = float(np.median(np.abs(w[f"e_{s_}"]))) if w[f"e_{s_}"].notna().any() else np.nan
                ff = w.loc[w.fok, f"f_{s_}"]
                row[f"fmed_{s_}"] = float(np.median(np.abs(ff))) if ff.notna().any() and len(ff) else np.nan
            # non-overlapping windows: offsets that are multiples of k
            no = w[w.offset % k == 0]
            for s_ in ("never", "always", "shrink"):
                row[f"nmed_{s_}"] = float(np.median(np.abs(no[f"e_{s_}"]))) if len(no) else np.nan
            row["n_nonoverlap"] = len(no)
            # posterior risk of the shrinkage estimate for tolerance eps; observed exceedance on rest / forward
            for eps in (0.03, 0.05):
                sdp = np.sqrt(vpost)
                row[f"Rpred_{int(eps*100)}"] = float(norm.cdf(-np.log1p(eps) / sdp) + norm.cdf(np.log1p(-eps) / sdp)) if sdp > 0 else 0.0
                row[f"Robs_{int(eps*100)}"] = float((np.abs(w.e_shrink) > eps).mean())
                row[f"Rfwd_{int(eps*100)}"] = float((np.abs(w.loc[w.fok, "f_shrink"]) > eps).mean()) if w.fok.any() else np.nan
            rows.append(row)
            if scheme == "lsto":
                keep = ["k", "offset", "fok"] + [f"e_{s_}" for s_ in EN.STRATS] + [f"f_{s_}" for s_ in EN.STRATS]
                WIN.append(w[keep].assign(case=r.case, level=r.level).astype({"k": "int16", "offset": "int32"}))
CK = pd.DataFrame(rows)
CK.to_csv(os.path.join(C.WORK, "rev_case_k.csv"), index=False)
WW = pd.concat(WIN, ignore_index=True)
WW.to_parquet(os.path.join(C.WORK, "rev_windows.parquet"), index=False)
print("windows", len(WW), "%.0f s" % (time.time() - t0), flush=True)

LEV = ["L1", "L2", "L3", "L4", "L5"]


def p90_balanced(w, col):
    v = np.abs(w[col].values); ok = np.isfinite(v)
    if not ok.any(): return np.nan
    wt = 1.0 / w.groupby("case")[col].transform("size").values
    return EN.wquant(v[ok], wt[ok], 0.9)


def boot_median(c, col):
    if len(c) < 2: return (np.nan, np.nan)
    x = c[col].values; ok = np.isfinite(x)
    if ok.sum() < 2: return (np.nan, np.nan)
    c = c[ok]; x = x[ok]
    vals = []
    for wt in EN.unit_bootstrap_weights(c.src_unit.values, c.tgt_unit.values, rng, NB):
        if wt.sum() == 0: continue
        vals.append(EN.wmedian(x, wt))
    return tuple(np.quantile(vals, [0.025, 0.975]))


# ---------------------------------------------------------------- R1-R5 strategy table
out = []
L = CK[CK.scheme == "lsto"]
for lev in LEV:
    for k in KS:
        c = L[(L.level == lev) & (L.k == k)]
        if not len(c): continue
        w = WW[(WW.level == lev) & (WW.k == k)]
        r = dict(level=lev, k=k, cases=len(c), median_w=float(c.w.median()))
        for s_ in EN.STRATS:
            r[f"{s_}_med"] = float(c[f"med_{s_}"].median())
            r[f"{s_}_lo"], r[f"{s_}_hi"] = boot_median(c, f"med_{s_}") if k in (14, 60) else (np.nan, np.nan)
            r[f"{s_}_p90"] = p90_balanced(w, f"e_{s_}")
            r[f"{s_}_fmed"] = float(c[f"fmed_{s_}"].median())
            r[f"{s_}_fp90"] = p90_balanced(w[w.fok], f"f_{s_}")
        for s_ in ("never", "always", "shrink"):
            r[f"{s_}_nmed"] = float(c[f"nmed_{s_}"].median())
        r["shrink_le_never"] = float((c.med_shrink <= c.med_never + 1e-12).mean())
        r["shrink_le_always"] = float((c.med_shrink <= c.med_always + 1e-12).mean())
        r["shrink_le_prior"] = float((c.med_shrink <= c.med_prior + 1e-12).mean())
        out.append(r)
T3 = pd.DataFrame(out)
T3.to_csv(os.path.join(C.TAB, "rev_table3_strategies.csv"), index=False)

# prior scheme comparison (shrink only)
pv = CK.pivot_table(index=["level", "k"], columns="scheme", values="med_shrink", aggfunc="median").reset_index()
pv.to_csv(os.path.join(C.TAB, "rev_prior_schemes.csv"), index=False)
print("strategies done %.0f s" % (time.time() - t0), flush=True)

# ---------------------------------------------------------------- R6 decision boundaries
B = []
subsets = {"all": lambda d: d, "open_only (no L5)": lambda d: d[d.level != "L5"],
           "no_flagged": lambda d: d[~d.flagged], "L2-L4": lambda d: d[d.level.isin(["L2", "L3", "L4"])]}
for k in KS:
    base = L[(L.k == k) & (L.level != "L1")].copy()
    base["win"] = (base.med_always < base.med_never).astype(float)
    base["x_oracle"] = np.log(np.clip(base.abs_lnc, 1e-5, None) / np.sqrt(base.s2))
    base["x_oper"] = np.log(np.sqrt(base.tau2) / np.sqrt(base.s2))
    for name, f in subsets.items():
        d = f(base)
        for kind in ("oracle", "oper"):
            r50, _ = EN.logit_r50(d[f"x_{kind}"].values, d.win.values)
            bs = []
            if k == 14 or name == "all":
                for wt in EN.unit_bootstrap_weights(d.src_unit.values, d.tgt_unit.values, rng, NB):
                    if wt.sum() == 0: continue
                    rb, _ = EN.logit_r50(d[f"x_{kind}"].values, d.win.values, wt)
                    if np.isfinite(rb) and rb < 1e3: bs.append(rb)
            lo, hi = np.quantile(bs, [0.025, 0.975]) if len(bs) > 50 else (np.nan, np.nan)
            # decision accuracy of the frozen rule "recalibrate if ratio > r50"
            pred = (np.exp(d[f"x_{kind}"]) > r50).astype(float)
            B.append(dict(k=k, subset=name, kind=kind, cases=len(d), r50=r50, lo=lo, hi=hi, n_boot=len(bs),
                          accuracy=float((pred == d.win).mean()), share_win=float(d.win.mean())))
TB = pd.DataFrame(B)
TB.to_csv(os.path.join(C.TAB, "rev_table_boundary.csv"), index=False)
print("boundaries done %.0f s" % (time.time() - t0), flush=True)

# ---------------------------------------------------------------- R7 posterior risk: reliability and k*
R = []
for lev in LEV:
    for k in KS:
        c = L[(L.level == lev) & (L.k == k)]
        if not len(c): continue
        for eps in (3, 5):
            R.append(dict(level=lev, k=k, eps_pct=eps, pred=float(c[f"Rpred_{eps}"].median()), obs_rest=float(c[f"Robs_{eps}"].median()),
                          obs_fwd=float(c[f"Rfwd_{eps}"].median()), sd_post_pct=100 * float(np.sqrt(c.vpost).median())))
TR = pd.DataFrame(R)
TR.to_csv(os.path.join(C.TAB, "rev_table_risk.csv"), index=False)
# calibration of predicted risk across all case-k pairs (bins)
cal = []
for eps in (3, 5):
    d = L[L.level != "L1"][[f"Rpred_{eps}", f"Robs_{eps}", f"Rfwd_{eps}"]].dropna()
    bins = pd.cut(d[f"Rpred_{eps}"], [-0.001, 0.01, 0.05, 0.1, 0.2, 0.4, 1.0])
    g = d.groupby(bins, observed=True).agg(pred=(f"Rpred_{eps}", "mean"), obs=(f"Robs_{eps}", "mean"), fwd=(f"Rfwd_{eps}", "mean"),
                                           n=(f"Rpred_{eps}", "size")).reset_index()
    g["eps_pct"] = eps; cal.append(g)
pd.concat(cal).to_csv(os.path.join(C.TAB, "rev_risk_calibration.csv"), index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
cols = ["level", "k", "cases"] + [f"{s}_med" for s in EN.STRATS] + [f"{s}_p90" for s in EN.STRATS]
print(T3[cols].round(4).to_string(index=False))
print(T3[T3.k.isin([14, 30])][["level", "k"] + [f"{s}_fmed" for s in ("never", "always", "shrink", "prior", "seasonal")] +
                               [f"{s}_fp90" for s in ("never", "always", "shrink")] + [f"{s}_nmed" for s in ("never", "always", "shrink")]].round(4).to_string(index=False))
print(T3[T3.k == 14][["level"] + [f"{s}_{x}" for s in ("never", "always", "shrink") for x in ("lo", "hi")]].round(4).to_string(index=False))
print(pv.round(4).to_string(index=False))
print(TB.round(3).to_string(index=False))
print(TR.round(3).to_string(index=False))
print(pd.read_csv(os.path.join(C.TAB, "rev_risk_calibration.csv")).round(3).to_string(index=False))
print("done %.0f s" % (time.time() - t0))
