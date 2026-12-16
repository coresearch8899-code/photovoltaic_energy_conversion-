"""Run all transfer cases on five levels and score zero-shot and recalibrated energy predictions.

L1 laboratory -> field      IEA PVPS Task 13 module (IEC 61853 parameters only)            1 case
L2 same unit, next year     year A model -> year B data (both directions)                   PVDAQ + CRH units
L3 same hardware, climates  RTC baseline systems (identical modules, tilt, size)            12 pairs
L4 across systems           PVDAQ units with consistent nameplate, non-RTC-RTC pairs        78 pairs
L5 temperate -> tropical    PVDAQ units -> Chiang Rai rooftop zones                          20 pairs
Outputs: work/cases.csv (one row per case), work/windows.csv.gz (one row per case x k x window).
"""
import glob, os, sys, time
import numpy as np, pandas as pd
from scipy.interpolate import RegularGridInterpolator
import ecgb_core as C

KS = [3, 7, 14, 30, 60]
t0 = time.time()
_dct = os.path.join(C.WORK, "daily_case_tables.csv.gz")
if os.path.exists(_dct):
    os.remove(_dct)  # the file is written in append mode below; a rerun must not duplicate it


# ---------------------------------------------------------------- units
def split_years(h):
    d0 = h.day.min()
    a = h[h.day < d0 + pd.Timedelta(days=365)]
    b = h[(h.day >= d0 + pd.Timedelta(days=365)) & (h.day < d0 + pd.Timedelta(days=730))]
    return a, b


H, PH, G_own, SIG = {}, {}, {}, {}
for s in C.PVDAQ_MAIN + C.CRH + C.PVDAQ_L2ONLY:
    kw = C.effective_kw(s) if s in C.PVDAQ_L2ONLY else None
    h = C.load(s, kw_override=kw)
    H[s] = h
    PH[s] = C.fit(h)
    G_own[s] = C.daily(h, C.predict(PH[s], h))
    SIG[s] = C.sigma_k(G_own[s], KS)
    print(s, len(h), "days", G_own[s].shape[0], {k: round(v, 3) for k, v in PH[s].items()}, flush=True)
pd.DataFrame(PH).T.to_csv(os.path.join(C.WORK, "params_full_record.csv"))
pooled_sigma = {k: float(np.nanmedian([SIG[s][k] for s in C.PVDAQ_MAIN])) for k in KS}


def case_row(level, src, tgt, P_src, h_t, g, sig, extra=None):
    """Zero-shot diagnostics for one case."""
    E, Pp = g.E.sum(), g.P.sum()
    mon = g.groupby(g.index.to_period("M")).sum()
    mon = mon[mon.E > 0]
    lr = np.log(mon.E / mon.P) - np.log(E / Pp)
    r = dict(level=level, src=src, tgt=tgt, n_days=len(g), e0=Pp / E - 1, ln_true_scale=np.log(E / Pp),
             seasonal_sd=float(lr.std()), seasonal_range=float(lr.max() - lr.min()),
             **{f"sig2_k{k}": sig[k] for k in KS})
    if "tmod" in h_t and h_t.tmod.notna().all():
        tm = C.tm_faiman(P_src, h_t.poa, h_t.ta, h_t.ws)
        r.update(tm_rmse=float(np.sqrt(np.mean((tm - h_t.tmod) ** 2))), tm_bias=float(np.mean(tm - h_t.tmod)))
    if extra: r.update(extra)
    return r


cases, G_case = [], {}


def add(level, src, tgt, P_src, h_t, sig, P_tgt_own=None):
    pred = C.predict(P_src, h_t)
    g = C.daily(h_t, pred)
    extra = {}
    if P_tgt_own is not None:  # N2 diagnostic: thermal parameters of the source, everything else target-own
        P_sw = dict(P_tgt_own); P_sw.update(u0=P_src["u0"], u1=P_src["u1"])
        p_own = C.predict(P_tgt_own, h_t); p_sw = C.predict(P_sw, h_t)
        dT = (C.tm_faiman(P_sw, h_t.poa, h_t.ta, h_t.ws) - C.tm_faiman(P_tgt_own, h_t.poa, h_t.ta, h_t.ws)).values
        extra = dict(e_th=p_sw.sum() / p_own.sum() - 1, dT_w=float(np.sum(h_t.poa.values * dT) / h_t.poa.sum()),
                     e_th_hat=P_tgt_own["gamma"] * float(np.sum(h_t.poa.values * dT) / h_t.poa.sum()), gamma_tgt=P_tgt_own["gamma"])
    cid = len(cases)
    cases.append(dict(case=cid, **case_row(level, src, tgt, P_src, h_t, g, sig, extra)))
    G_case[cid] = g


# L2: same unit, next year (both directions)
for s in C.PVDAQ_MAIN + C.CRH + C.PVDAQ_L2ONLY:
    a, b = split_years(H[s])
    if a.day.nunique() < 200 or b.day.nunique() < 200:
        print("L2 skip", s, a.day.nunique(), b.day.nunique()); continue
    for (src_h, tgt_h, tag) in ((a, b, "A->B"), (b, a, "B->A")):
        Ps = C.fit(src_h); Pt = C.fit(tgt_h)
        sig = C.sigma_k(C.daily(src_h, C.predict(Ps, src_h)), KS)
        add("L2", f"{s}:{tag}", s, Ps, tgt_h, sig, Pt)
print("L2 done", time.time() - t0, flush=True)

# L3, L4, L5
for s in C.PVDAQ_MAIN:
    for t in C.PVDAQ_MAIN + C.CRH:
        if s == t: continue
        if t in C.CRH: lev = "L5"
        elif s in C.RTC and t in C.RTC: lev = "L3"
        else: lev = "L4"
        add(lev, str(s), t, PH[s], H[t], SIG[s], PH[t])
print("L3-L5 done", time.time() - t0, flush=True)

# L1: laboratory -> field (IEA PVPS Task 13). ECGB_SKIP_L1=1 (run_open_analysis.py --no-l1) omits this case
# when the Task 13 files are not available; L1 is appended last, so the other case ids are unchanged.
if os.environ.get("ECGB_SKIP_L1", "") == "1":
    print("L1 skipped (ECGB_SKIP_L1=1): Task 13 case not evaluated", flush=True)
else:
    D = os.path.join(C.DATA, "iea_t13")
    x = pd.read_excel(os.path.join(D, "characterization__characterization"), header=None)
    G_lab = x.iloc[8:15, 0].astype(float).values; T_lab = x.iloc[7, 1:5].astype(float).values
    P_lab = x.iloc[8:15, 1:5].astype(float).values; delta = float(x.iloc[8, 10]) / 100
    u0_lab, u1_lab = float(x.iloc[8, 20]), float(x.iloc[8, 21]); P_stc = float(x.iloc[9, 2])
    u_pmax = float(x.iloc[8, 5])  # expanded uncertainty (k=2) of the power rating, as a fraction
    full = P_lab.copy()
    for i in range(full.shape[0]):
        for j in range(full.shape[1]):
            if not np.isfinite(full[i, j]): full[i, j] = full[i, 1] * (1 + delta * (T_lab[j] - 25))
    interp = RegularGridInterpolator((G_lab[::-1], T_lab), full[::-1], bounds_error=False, fill_value=None)
    fs = sorted(glob.glob(os.path.join(D, "20*__*")))
    d = pd.concat((pd.read_csv(f, sep=";", skipinitialspace=True) for f in fs), ignore_index=True)
    d.columns = [c.strip() for c in d.columns]
    d.index = pd.to_datetime(d["Date"] + " " + d["Time"], format="%d.%m.%Y %H:%M:%S")
    d = d[d.Gpoa.between(50, 1300) & d.Pm.between(1, 1.2 * P_stc) & d.Tbom.between(-20, 85) & d.WIND_SPEED.ge(0)
          & (d.Pm / (P_stc * d.Gpoa / 1000)).between(0.5, 1.2)].copy()
    tm_lab = d.AIR_TEMP + d.Gpoa / (u0_lab + u1_lab * d.WIND_SPEED)
    d["pred"] = interp(np.column_stack([d.Gpoa.clip(100, 1100), tm_lab.clip(-20, 90)]))
    d["pred_simple"] = P_stc * d.Gpoa / 1000 * (1 + delta * (tm_lab - 25))
    d["pred_meas_T"] = interp(np.column_stack([d.Gpoa.clip(100, 1100), d.Tbom.clip(-20, 90)]))
    d["day"] = d.index.normalize()
    dd = d.groupby("day").agg(E=("Pm", "sum"), P=("pred", "sum"), n=("Pm", "size"))
    g1 = dd[dd.n >= 12][["E", "P", "n"]]
    cid = len(cases)
    row = dict(case=cid, level="L1", src="IEC61853 lab", tgt="T13 module", n_days=len(g1), e0=g1.P.sum() / g1.E.sum() - 1,
               ln_true_scale=np.log(g1.E.sum() / g1.P.sum()), **{f"sig2_k{k}": pooled_sigma[k] for k in KS},
               tm_rmse=float(np.sqrt(np.mean((tm_lab - d.Tbom) ** 2))), tm_bias=float(np.mean(tm_lab - d.Tbom)),
               e_th=d.pred.sum() / d.pred_meas_T.sum() - 1, e0_simple=d.pred_simple.sum() / d.Pm.sum() - 1,
               e0_measT=d.pred_meas_T.sum() / d.Pm.sum() - 1, tau_lab=u_pmax / 2)
    mon = g1.groupby(g1.index.to_period("M")).sum(); lr = np.log(mon.E / mon.P) - np.log(g1.E.sum() / g1.P.sum())
    row.update(seasonal_sd=float(lr.std()), seasonal_range=float(lr.max() - lr.min()))
    cases.append(row); G_case[cid] = g1
    print("L1 done", {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)

CS = pd.DataFrame(cases)
CS["flagged"] = CS.apply(lambda r: any(str(f) in str(r.src).split(":")[0] or str(f) == str(r.tgt) for f in C.FLAGGED), axis=1)

# ---------------------------------------------------------------- recalibration strategies
W = []
for _, r in CS.iterrows():
    lev = r.level
    if lev == "L1":
        m, tau2 = 0.0, r.tau_lab ** 2  # prior = laboratory rating uncertainty
    else:
        others = CS[(CS.level == lev) & (CS.tgt != r.tgt)]
        m, tau2 = float(others.ln_true_scale.mean()), float(others.ln_true_scale.var())
    for k in KS:
        s2 = r[f"sig2_k{k}"]
        w = C.strategies(G_case[r.case], k, m, tau2, s2)
        if len(w):
            W.append(w.assign(case=r.case, level=lev, prior_m=m, prior_tau2=tau2))
WW = pd.concat(W, ignore_index=True)
CS.to_csv(os.path.join(C.WORK, "cases.csv"), index=False)
WW.to_csv(os.path.join(C.WORK, "windows.csv.gz"), index=False)
for cid, g in G_case.items():
    g.assign(case=cid).to_csv(os.path.join(C.WORK, "daily_case_tables.csv.gz"), mode="a", header=cid == 0, index=True)
print("cases", len(CS), "windows", len(WW), "time %.0f s" % (time.time() - t0))
