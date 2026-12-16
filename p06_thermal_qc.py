"""Revision: thermal accounting relation, gamma identifiability, data coverage, and QC sensitivity.

T1  e_th: model swap vs (a) first-order gamma * dT_G (irradiance weights), (b) gamma * dT_W (weights W = G/G0 [1 + a ln G/G0]),
    (c) exact accounting identity gamma dT_W / (1 + gamma (Tbar_W,ref - 25)) -- identical to the model by construction.
T2  gamma profile for units whose gamma sits at the bound 0 (CRH-A, CRH-B, PVDAQ 1278): SSE with gamma fixed on a grid.
T3  data coverage: valid hours / daylight hours (solar elevation > 5 deg) between first and last day.
T4  QC sensitivity: the whole L2-L5 pipeline rebuilt under "minimal", "base" and "strict" QC; level medians at k = 14 d
    and the operational/oracle boundaries.
Outputs: tables/rev_thermal_exact.csv, rev_gamma_profile.csv, rev_coverage.csv, rev_qc_sensitivity.csv
"""
import os, time
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import ecgb_core as C
import ecgb_engine as EN

t0 = time.time()
UNITS = C.PVDAQ_MAIN + C.CRH
G0 = 1000.0


def split_years(h):
    d0 = h.day.min()
    return (h[h.day < d0 + pd.Timedelta(days=365)],
            h[(h.day >= d0 + pd.Timedelta(days=365)) & (h.day < d0 + pd.Timedelta(days=730))])


def build(qc):
    """Rebuild all L2-L5 cases under one QC mode. Returns case table, daily tables, fitted params, hourly data."""
    H = {s: C.load(s, qc=qc) for s in UNITS}
    PH = {s: C.fit(H[s]) for s in UNITS}
    SIG = {s: C.sigma_k(C.daily(H[s], C.predict(PH[s], H[s])), [14]) for s in UNITS}
    cases, G = [], {}

    def add(level, src, tgt, P, h, sig):
        g = C.daily(h, C.predict(P, h))
        cid = len(cases)
        cases.append(dict(case=cid, level=level, src=str(src), tgt=str(tgt), src_unit=str(src).split(":")[0], tgt_unit=str(tgt),
                          e0=g.P.sum() / g.E.sum() - 1, ln_true_scale=np.log(g.E.sum() / g.P.sum()), sig2_k14=sig[14],
                          flagged=any(str(f) in (str(src).split(":")[0], str(tgt)) for f in C.FLAGGED)))
        G[cid] = g
    for s in UNITS:
        a, b = split_years(H[s])
        if a.day.nunique() < 200 or b.day.nunique() < 200: continue
        for sh, th, tag in ((a, b, "A->B"), (b, a, "B->A")):
            Ps = C.fit(sh)
            add("L2", f"{s}:{tag}", s, Ps, th, C.sigma_k(C.daily(sh, C.predict(Ps, sh)), [14]))
    for s in C.PVDAQ_MAIN:
        for t in C.PVDAQ_MAIN + C.CRH:
            if s == t: continue
            lev = "L5" if t in C.CRH else ("L3" if s in C.RTC and t in C.RTC else "L4")
            add(lev, s, t, PH[s], H[t], SIG[s])
    return pd.DataFrame(cases), G, PH, H


def prior(cs, r):
    if r.level == "L5":
        o = cs[cs.level == "L4"]
    else:
        bad = {r.src_unit, r.tgt_unit}
        o = cs[(cs.level == r.level) & ~cs.tgt_unit.isin(bad) & ~cs.src_unit.isin(bad)]
    return float(o.ln_true_scale.mean()), float(o.ln_true_scale.var())


# ---------------------------------------------------------------- T4 QC sensitivity (also provides base data for T1-T3)
rng = np.random.default_rng(7)
QCR, keep = [], {}
for qc in ("minimal", "base", "strict"):
    cs, G, PH, H = build(qc)
    keep[qc] = (cs, G, PH, H)
    rows = []
    for _, r in cs.iterrows():
        m, tau2 = prior(cs, r)
        w = EN.evaluate(G[r.case], 14, m, tau2, r.sig2_k14)
        if not len(w): continue
        rows.append(dict(case=r.case, level=r.level, src_unit=r.src_unit, tgt_unit=r.tgt_unit, flagged=r.flagged, tau2=tau2, s2=r.sig2_k14,
                         abs_lnc=abs(r.ln_true_scale), e0=abs(r.e0),
                         **{f"med_{s}": float(np.median(np.abs(w[f"e_{s}"]))) for s in ("never", "always", "shrink")}))
    ck = pd.DataFrame(rows)
    ck["win"] = (ck.med_always < ck.med_never).astype(float)
    for lev in ["L2", "L3", "L4", "L5"]:
        c = ck[ck.level == lev]
        QCR.append(dict(qc=qc, level=lev, cases=len(c), e0_med=c.e0.median(), never=c.med_never.median(),
                        always=c.med_always.median(), shrink=c.med_shrink.median(), win_share=c.win.mean()))
    for kind, x in (("oracle", np.log(np.clip(ck.abs_lnc, 1e-5, None) / np.sqrt(ck.s2))), ("oper", np.log(np.sqrt(ck.tau2 / ck.s2)))):
        r50, _ = EN.logit_r50(x.values, ck.win.values)
        QCR.append(dict(qc=qc, level=f"boundary_{kind}", cases=len(ck), e0_med=np.nan, never=np.nan, always=np.nan, shrink=np.nan,
                        win_share=r50))
    # data retained relative to base
    QCR.append(dict(qc=qc, level="hours_retained", cases=int(sum(len(H[s]) for s in UNITS)), e0_med=np.nan, never=np.nan,
                    always=np.nan, shrink=np.nan, win_share=np.nan))
    print(qc, "done %.0f s" % (time.time() - t0), flush=True)
TQ = pd.DataFrame(QCR)
TQ.to_csv(os.path.join(C.TAB, "rev_qc_sensitivity.csv"), index=False)

cs, G, PH, H = keep["base"]

# ---------------------------------------------------------------- T1 thermal accounting relation
T1 = []
for _, r in cs[cs.level.isin(["L2", "L3", "L4"])].iterrows():
    t = int(r.tgt_unit); P_t = PH[t]
    if P_t["gamma"] > -1e-4: continue
    h = H[t]
    if r.level == "L2":
        a, b = split_years(h); src_h = a if r.src.endswith("A->B") else b; h = b if r.src.endswith("A->B") else a
        P_s = C.fit(src_h); P_t = C.fit(h)
        if P_t["gamma"] > -1e-4: continue
    else:
        P_s = PH[int(r.src_unit)]
    Psw = dict(P_t); Psw.update(u0=P_s["u0"], u1=P_s["u1"])
    T_ref = C.tm_faiman(P_t, h.poa, h.ta, h.ws).values; T_src = C.tm_faiman(Psw, h.poa, h.ta, h.ws).values
    g = h.poa.values / G0
    W = g * (1 + P_t["a"] * np.log(np.clip(h.poa.values, 1, None) / G0))
    gam = P_t["gamma"]
    e_model = C.p_model(Psw, h.poa, T_src).sum() / C.p_model(P_t, h.poa, T_ref).sum() - 1
    dTG = np.sum(g * (T_src - T_ref)) / g.sum()
    dTW = np.sum(W * (T_src - T_ref)) / W.sum()
    TbarW = np.sum(W * T_ref) / W.sum()
    T1.append(dict(level=r.level, src=r.src, tgt=r.tgt, gamma=gam, dT_G=dTG, dT_W=dTW, Tbar_W=TbarW, e_model=e_model,
                   e_first=gam * dTG, e_firstW=gam * dTW, e_exact=gam * dTW / (1 + gam * (TbarW - 25))))
TT = pd.DataFrame(T1)
TT.to_csv(os.path.join(C.TAB, "rev_thermal_exact.csv"), index=False)

# ---------------------------------------------------------------- T2 gamma profile
GP = []
for s in [u for u in (9002, 9003, 1278, 1403) if u in H]:  # 1403 as an identified reference; CRH absent in open-only mode
    h = H[s]
    grid = np.round(np.arange(-0.0060, 0.00001, 0.0005), 5)
    sse = []
    for gm in grid:
        res = least_squares(lambda p: C.p_model(dict(k=p[0], gamma=gm, a=p[1]), h.poa, h.tmod) - h.pn, [0.9, 0.0],
                            bounds=([0.05, -0.3], [50, 0.3]))
        sse.append(2 * res.cost)
    sse = np.array(sse)
    Tg = h.tmod.values; Gg = h.poa.values
    for gm, e in zip(grid, sse):
        GP.append(dict(unit=s, gamma_pct=100 * gm, rel_sse=e / sse.min() - 1, corr_T_G=float(np.corrcoef(Tg, Gg)[0, 1]),
                       n=len(h)))
TG = pd.DataFrame(GP)
TG.to_csv(os.path.join(C.TAB, "rev_gamma_profile.csv"), index=False)

# ---------------------------------------------------------------- T3 coverage
CV = []
for s in UNITS:
    h = H[s]
    d0, d1 = h.index.min().normalize(), h.index.max().normalize() + pd.Timedelta(hours=23)
    dl = C.daylight_hours(s, d0, d1)
    CV.append(dict(unit=s, first=str(d0.date()), last=str(d1.date()), valid_hours=len(h), daylight_hours=dl,
                   coverage=len(h) / dl, valid_days=h.day.nunique()))
TCv = pd.DataFrame(CV)
TCv.to_csv(os.path.join(C.TAB, "rev_coverage.csv"), index=False)

pd.set_option("display.width", 250)
print(TQ.round(4).to_string(index=False))
print(TT.groupby("level").apply(lambda d: pd.Series(dict(
    n=len(d), max_err_first=np.abs(d.e_first - d.e_model).max(), max_err_firstW=np.abs(d.e_firstW - d.e_model).max(),
    max_err_exact=np.abs(d.e_exact - d.e_model).max(), r2_first=1 - np.sum((d.e_first - d.e_model) ** 2) / np.sum((d.e_model - d.e_model.mean()) ** 2))),
    include_groups=False).to_string())
print(TG.pivot(index="gamma_pct", columns="unit", values="rel_sse").round(4).to_string())
print(TG.groupby("unit").corr_T_G.first())
print(TCv.round(3).to_string(index=False))
print("done %.0f s" % (time.time() - t0))
