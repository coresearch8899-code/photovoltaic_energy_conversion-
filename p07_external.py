"""External hold-out test on PVDAQ systems never used in the main analysis (open data only).

Rules fixed BEFORE looking at the external results:
  * inclusion: fixed tilt, POA + power present, >= 200 valid days, raw P/(G kWp) ratio in 0.5-1.2 (nameplate consistent
    with the metered channel), clock offset = local standard time from longitude when the clear-sky estimate differs by 1 h
  * sources: the ten main PVDAQ models, fitted on their full record (as in the main analysis)
  * frozen from the main analysis (no re-estimation on external data): prior m, tau2 of the L4 level; source sigma_k;
    the oracle 50 % boundary at each k; the strategies and their constants (2 sigma, 2.576 conflict check)
  * L2x (same unit, next year) only for external units with a module-temperature sensor
Outputs: tables/ext_*.csv, work/ext_case_k.csv
"""
import json, os, time
import numpy as np, pandas as pd
from scipy.stats import norm
import ecgb_core as C
import ecgb_engine as EN

t0 = time.time()
KS = [3, 7, 14, 30, 60]
rng = np.random.default_rng(42)
ME = json.load(open(os.path.join(C.DATA, "meta_ext.json")))
CSm = pd.read_csv(os.path.join(C.WORK, "cases.csv"))
TBm = pd.read_csv(os.path.join(C.TAB, "rev_table_boundary.csv"))
R50 = TBm[(TBm.subset == "all") & (TBm.kind == "oracle")].set_index("k").r50.to_dict()
PRIOR = {lev: (float(CSm[CSm.level == lev].ln_true_scale.mean()), float(CSm[CSm.level == lev].ln_true_scale.var())) for lev in ("L2", "L4")}

# ---------------------------------------------------------------- external units: inclusion and clock rule
ext, excl = [], {}
for sid, m in ME.items():
    if "error" in m: excl[sid] = "no POA in the best-covered years"; continue
    if not (0.5 <= float(m["pr_raw"]) <= 1.2): excl[sid] = f"P/(G kWp) = {float(m['pr_raw']):.2f}"; continue
    if float(m["clock_r"]) < 0.7: excl[sid] = f"POA vs clear-sky correlation {float(m['clock_r']):.2f} (< 0.7)"; continue
    ext.append(int(sid))


def load_ext(sid):
    m = ME[str(sid)]
    std = int(round(-m["lon"] / 15.0))
    shift = std - int(m["utc_shift_h"]) if abs(std - int(m["utc_shift_h"])) == 1 else 0
    h = C.load(sid, ext=True)
    if shift:  # re-index to local standard time -> UTC; rejoin ERA5 by re-loading with shifted hourly file
        raw = pd.read_csv(C.hourly_path(sid, True), index_col=0, parse_dates=True)
        raw.index = raw.index + pd.Timedelta(hours=shift)
        tmp = os.path.join(C.DATA, "pvdaq_ext", f"hourly_{sid}_std.csv"); raw.to_csv(tmp)
        bak = C.hourly_path
        C.hourly_path = lambda s, e=False, _t=tmp: _t if (s == sid and e) else bak(s, e)
        h = C.load(sid, ext=True); C.hourly_path = bak
    return h, shift


H, SHIFT = {}, {}
for s in ext:
    h, sh = load_ext(s)
    if h.day.nunique() < 200: excl[str(s)] = f"{h.day.nunique()} valid days"; continue
    H[s], SHIFT[s] = h, sh
print("external units", list(H), "excluded", excl, "%.0f s" % (time.time() - t0), flush=True)

# sources (main PVDAQ models)
SRC, SIG = {}, {}
for s in C.PVDAQ_MAIN:
    h = C.load(s); P = C.fit(h)
    SRC[s] = P; SIG[s] = C.sigma_k(C.daily(h, C.predict(P, h)), KS)

rows, cases = [], []
for t, h in H.items():
    for s in C.PVDAQ_MAIN:
        g = C.daily(h, C.predict(SRC[s], h))
        cases.append(dict(level="L4x", src=str(s), tgt=str(t), g=g, sig=SIG[s], prior=PRIOR["L4"]))
    # L2x: same unit next year, only with a module-temperature sensor
    if h.tmod.notna().mean() > 0.8:
        hh = h.dropna(subset=["tmod"]); hh = hh[hh.tmod.between(-30, 90)]
        d0 = hh.day.min()
        a = hh[hh.day < d0 + pd.Timedelta(days=365)]; b = hh[(hh.day >= d0 + pd.Timedelta(days=365)) & (hh.day < d0 + pd.Timedelta(days=730))]
        if a.day.nunique() >= 200 and b.day.nunique() >= 200:
            for sh, th, tag in ((a, b, "A->B"), (b, a, "B->A")):
                Ps = C.fit(sh); sg = C.sigma_k(C.daily(sh, C.predict(Ps, sh)), KS)
                cases.append(dict(level="L2x", src=f"{t}:{tag}", tgt=str(t), g=C.daily(th, C.predict(Ps, th)), sig=sg, prior=PRIOR["L2"]))
print("cases", len(cases), "%.0f s" % (time.time() - t0), flush=True)

WIN = []
for ci, c in enumerate(cases):
    g = c["g"]; lnc = float(np.log(g.E.sum() / g.P.sum())); m, tau2 = c["prior"]
    for k in KS:
        s2 = c["sig"][k]
        w = EN.evaluate(g, k, m, tau2, s2)
        if not len(w): continue
        vpost = tau2 * s2 / (tau2 + s2)
        r = dict(case=ci, level=c["level"], src_unit=c["src"].split(":")[0], tgt_unit=c["tgt"], k=k, e0=g.P.sum() / g.E.sum() - 1,
                 abs_lnc=abs(lnc), s2=s2, tau2=tau2, n_win=len(w))
        for s_ in EN.STRATS:
            r[f"med_{s_}"] = float(np.median(np.abs(w[f"e_{s_}"]))) if w[f"e_{s_}"].notna().any() else np.nan
            ff = w.loc[w.fok, f"f_{s_}"]
            r[f"fmed_{s_}"] = float(np.median(np.abs(ff))) if len(ff) and ff.notna().any() else np.nan
        sdp = np.sqrt(vpost)
        r["Rpred_5"] = float(norm.cdf(-np.log1p(0.05) / sdp) + norm.cdf(np.log1p(-0.05) / sdp))
        r["Robs_5"] = float((np.abs(w.e_shrink) > 0.05).mean())
        rows.append(r)
        WIN.append(w.assign(case=ci, level=c["level"]))
CK = pd.DataFrame(rows); CK.to_csv(os.path.join(C.WORK, "ext_case_k.csv"), index=False)
WW = pd.concat(WIN, ignore_index=True)


def p90_balanced(w, col):
    v = np.abs(w[col].values); ok = np.isfinite(v)
    wt = 1.0 / w.groupby("case")[col].transform("size").values
    return EN.wquant(v[ok], wt[ok], 0.9) if ok.any() else np.nan


out = []
for lev in ("L2x", "L4x"):
    for k in KS:
        c = CK[(CK.level == lev) & (CK.k == k)]
        if not len(c): continue
        w = WW[(WW.level == lev) & (WW.k == k)]
        r = dict(level=lev, k=k, cases=len(c), targets=c.tgt_unit.nunique(), e0_med=float(c.e0.abs().median()))
        for s_ in EN.STRATS:
            r[f"{s_}_med"] = float(c[f"med_{s_}"].median()); r[f"{s_}_p90"] = p90_balanced(w, f"e_{s_}")
            r[f"{s_}_fmed"] = float(c[f"fmed_{s_}"].median())
        if k == 14:
            for s_ in ("never", "always", "shrink_cc"):
                vals = [EN.wmedian(c[f"med_{s_}"].values, wt) for wt in EN.unit_bootstrap_weights(c.src_unit.values, c.tgt_unit.values, rng, 2000) if wt.sum() > 0]
                r[f"{s_}_lo"], r[f"{s_}_hi"] = np.quantile(vals, [0.025, 0.975])
        win = (c.med_always < c.med_never).astype(float)
        ratio = c.abs_lnc / np.sqrt(c.s2)
        pred = (ratio > R50[k]).astype(float)
        r.update(share_win=float(win.mean()), frozen_rule_accuracy=float((pred == win).mean()),
                 frozen_r50=R50[k], refit_r50=EN.logit_r50(np.log(np.clip(ratio, 1e-5, None)).values, win.values)[0] if 0 < win.mean() < 1 else np.nan,
                 risk_pred_5=float(c.Rpred_5.median()), risk_obs_5=float(c.Robs_5.median()))
        out.append(r)
T = pd.DataFrame(out)
T.to_csv(os.path.join(C.TAB, "ext_table_strategies.csv"), index=False)
units = pd.DataFrame([dict(unit=s, name=ME[str(s)]["name"], climate=ME[str(s)]["climate"], kw=ME[str(s)]["kw"], tilt=ME[str(s)]["tilt"],
                           azimuth=ME[str(s)]["azimuth"], years="-".join(map(str, ME[str(s)]["years"])), valid_days=H[s].day.nunique(),
                           clock_shift_applied_h=SHIFT[s], tmod=bool(H[s].tmod.notna().mean() > 0.8)) for s in H])
units.to_csv(os.path.join(C.TAB, "ext_units.csv"), index=False)
pd.DataFrame([dict(unit=k, reason=v) for k, v in excl.items()]).to_csv(os.path.join(C.TAB, "ext_excluded.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 80)
print(units.to_string(index=False)); print(excl)
print(T[["level", "k", "cases", "targets", "e0_med"] + [f"{s}_med" for s in ("never", "always", "shrink", "shrink_cc", "seasonal")] +
        [f"{s}_p90" for s in ("never", "always", "shrink", "shrink_cc")] + ["share_win", "frozen_rule_accuracy", "frozen_r50", "refit_r50",
                                                                             "risk_pred_5", "risk_obs_5"]].round(4).to_string(index=False))
print(T[T.k == 14][["level"] + [c for c in T.columns if c.endswith("_lo") or c.endswith("_hi")]].round(4).to_string(index=False))
print("done %.0f s" % (time.time() - t0))
