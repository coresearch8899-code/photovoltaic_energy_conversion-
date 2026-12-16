"""R2 analyses. Every table below is computed from ONE window-level result table per scenario (same estimator,
same evaluation period, same case-balanced weighting), so that tail errors, exceedance shares and predicted risks agree.

Fixes found in the R1 code (p05):
  * the pooled risk calibration (Table S8) had no k filter: it pooled 130 cases x 5 window lengths = 650 case-k pairs
  * Table S7 / Fig. 6 used the MEDIAN over cases of the predicted risk and of the per-case exceedance share, while the
    caption said mean and the tail errors were case-balanced; here all are case-balanced means over windows
  * "open-only" removed L5 but kept the four L2 cases of the restricted Chiang Rai units (CRH-A/B) and their use in the
    L2 prior; here open = no restricted unit as source, target or prior member
  * the external L2x prior used the L2 pool including CRH-A/B; here it uses open L2 cases only

Scenarios (main data):
  main     all cases, priors from all cases (reproduces R1 numbers)
  open     open cases only, priors from open cases only (106 decision cases L2-L4)
  noflag   cases without PVDAQ 1278/1239, priors refitted without them
  chrono   L2 year A -> year B only (no model fitted on a later year), prior from other units' A -> B cases, forward evaluation
Risk: plain shrinkage (Var = V_post) and conflict-aware shrinkage (Var = sigma_k^2 when the conflict check fires),
each with and without a period-discrepancy term V_H estimated from training cases only (same level, source and target
units excluded; L5 uses L4; external levels use the open main fleet).
Also: site-cluster bootstrap, leave-one-site-out, QC sensitivity with the conflict check on open data, external hold-out
with open priors and the seasonal baseline, and the case manifest.
Outputs: tables/r2_*.csv, work/r2_*.parquet
"""
import json, os, time
import numpy as np, pandas as pd
from scipy.stats import norm
import ecgb_core as C
import ecgb_engine as EN

t0 = time.time()
KS = [3, 7, 14, 30, 60]
EPS = (3, 5)
NB = 2000
SEED = 20261212  # base seed; every bootstrap draws from EN.stream(SEED, tag) (R6)
RESTR = {"9002", "9003"}
STR = ["never", "always", "threshold", "shrink", "prior", "seasonal", "shrink_cc", "thr067", "thr1"]
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


CS = pd.read_csv(os.path.join(C.WORK, "cases.csv"))
DT = pd.read_csv(os.path.join(C.WORK, "daily_case_tables.csv.gz"), parse_dates=["day"]).set_index("day")
DTG = {c: g[["E", "P"]] for c, g in DT.groupby("case")}
CS["src_unit"] = CS.src.astype(str).str.split(":").str[0]
CS["tgt_unit"] = CS.tgt.astype(str)
CS["direction"] = np.where(CS.src.astype(str).str.endswith("A->B"), "A->B", np.where(CS.src.astype(str).str.endswith("B->A"), "B->A", ""))
CS["access"] = np.where(CS.src_unit.isin(RESTR) | CS.tgt_unit.isin(RESTR), "restricted", "open")

# ---------------------------------------------------------------- physical sites (single linkage within 2 km)
ME = json.load(open(os.path.join(C.DATA, "meta_ext.json")))
EXT_USED = [2, 33, 36, 1229, 1230, 1231, 1277, 1419, 3]
coord = {str(u): (C.META[str(u)]["lat"], C.META[str(u)]["lon"]) for u in C.PVDAQ_MAIN + C.CRH}
for u in EXT_USED:
    assert str(u) not in coord
    coord[str(u)] = (ME[str(u)]["lat"], ME[str(u)]["lon"])


def km(a, b):
    p1, p2 = np.radians(a[0]), np.radians(b[0]); dl = np.radians(b[1] - a[1])
    return 6371 * np.arccos(np.clip(np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl), -1, 1))


units = sorted(coord, key=lambda u: int(u)); parent = {u: u for u in units}
def root(u):
    while parent[u] != u: u = parent[u]
    return u
for i, a in enumerate(units):
    for b in units[i + 1:]:
        if km(coord[a], coord[b]) < 2.0: parent[root(b)] = root(a)
SITE = {u: "site_" + root(u) for u in units}
SITE_MEMBERS = pd.Series(SITE).groupby(pd.Series(SITE)).apply(lambda s: ",".join(sorted(s.index, key=int)))
say("sites:", SITE_MEMBERS.to_dict())
CS["src_site"] = CS.src_unit.map(lambda u: SITE.get(u, "lab"))
CS["tgt_site"] = CS.tgt_unit.map(lambda u: SITE.get(u, "lab"))

# ---------------------------------------------------------------- source seasonal profiles (as p05)
PROF = {}
for s in C.PVDAQ_MAIN + C.CRH:
    h = C.load(s); P = C.fit(h)
    PROF[str(s)] = EN.month_profile(C.daily(h, C.predict(P, h)))
    d0 = h.day.min()
    a = h[h.day < d0 + pd.Timedelta(days=365)]; b = h[(h.day >= d0 + pd.Timedelta(days=365)) & (h.day < d0 + pd.Timedelta(days=730))]
    for tag, hh in (("A->B", a), ("B->A", b)):
        if hh.day.nunique() >= 200:
            Ps = C.fit(hh); PROF[f"{s}:{tag}"] = EN.month_profile(C.daily(hh, C.predict(Ps, hh)))
say("profiles %.0f s" % (time.time() - t0))


# ---------------------------------------------------------------- engine
def prior(pool, r, excl="unit"):
    if r.level == "L1":
        return 0.0, r.tau_lab ** 2, np.array([], dtype=int)
    if r.level == "L5":
        o = pool[pool.level == "L4"]
    elif r.level == "L2r":  # restricted same-unit cases: prior from the open L2 cases only
        o = pool[(pool.level == "L2") & (pool.access == "open")]
    else:
        if excl == "tgt":  # leave-one-target-out
            o = pool[(pool.level == r.level) & (pool.tgt_unit != r.tgt_unit)]
        elif excl == "site":
            bad = {r.src_site, r.tgt_site}; o = pool[(pool.level == r.level) & ~pool.tgt_site.isin(bad) & ~pool.src_site.isin(bad)]
        else:
            bad = {r.src_unit, r.tgt_unit}; o = pool[(pool.level == r.level) & ~pool.tgt_unit.isin(bad) & ~pool.src_unit.isin(bad)]
    return float(o.ln_true_scale.mean()), float(o.ln_true_scale.var()), o.case.values


def run(pool, ev, ks=KS, excl="unit", G=DTG, prof_of=None):
    """Window-level table WW and case-k table CK for the cases in ev, priors from pool."""
    rows, wins, TR = [], [], {}
    for _, r in ev.iterrows():
        g = G[r.case]
        prof = prof_of(r) if prof_of else (PROF.get(str(r.src)) if r.level in ("L2", "L2r") else PROF.get(r.src_unit))
        m, tau2, tr = prior(pool, r, excl)
        TR[r.case] = tr
        for k in ks:
            s2 = r[f"sig2_k{k}"]
            w = EN.evaluate(g, k, m, tau2, s2, prof)
            if not len(w): continue
            vpost = tau2 * s2 / (tau2 + s2)
            conf = (np.abs(w.ln_c_hat.values - m) > 2.576 * np.sqrt(tau2 + s2))
            W = pd.DataFrame({"case": r.case, "level": r.level, "k": k, "fok": w.fok.values, "lc": w.ln_c_hat.values,
                              "theta_rest": w.theta_rest.values, "conflict": conf, "vpost": vpost, "s2": s2,
                              "offset": w.offset.values, "w": tau2 / (tau2 + s2), "m": m})
            for s_ in STR:
                W[f"e_{s_}"] = w[f"e_{s_}"].values; W[f"f_{s_}"] = w[f"f_{s_}"].values
            wins.append(W)
            row = dict(case=r.case, level=r.level, src_unit=r.src_unit, tgt_unit=r.tgt_unit, src_site=r.src_site, tgt_site=r.tgt_site,
                       k=k, m=m, tau2=tau2, s2=s2, vpost=vpost, abs_lnc=abs(r.ln_true_scale), ln_true=r.ln_true_scale, n_win=len(w),
                       n_fwd=int(w.fok.sum()), conflict_share=float(conf.mean()))
            for s_ in STR:
                e = np.abs(w[f"e_{s_}"]); f = np.abs(w.loc[w.fok, f"f_{s_}"])
                row[f"med_{s_}"] = float(e.median()) if e.notna().any() else np.nan
                row[f"fmed_{s_}"] = float(f.median()) if len(f) and f.notna().any() else np.nan
            # per-case excess variance over the model variance (used as training information for V_H)
            le_p = np.log1p(w.e_shrink.values); le_c = np.log1p(w.e_shrink_cc.values)
            var_c = np.where(conf, s2, vpost)
            row["ex_plain"] = float(np.mean(le_p ** 2) - vpost); row["ex_cc"] = float(np.mean(le_c ** 2 - var_c))
            for eps in EPS:
                row[f"obs_plain_{eps}"] = float((np.abs(w.e_shrink) > eps / 100).mean())
                row[f"obs_cc_{eps}"] = float((np.abs(w.e_shrink_cc) > eps / 100).mean())
            rows.append(row)
    return pd.DataFrame(rows), pd.concat(wins, ignore_index=True), TR


def bal_w(W):
    return 1.0 / W.groupby("case")["case"].transform("size").values


def p90(W, col):
    v = np.abs(W[col].values); ok = np.isfinite(v)
    return EN.wquant(v[ok], bal_w(W)[ok], 0.9) if ok.any() else np.nan


def strat_table(CK, WW, scen):
    out = []
    for (lev, k), c in CK.groupby(["level", "k"]):
        w = WW[(WW.level == lev) & (WW.k == k)]; wf = w[w.fok]
        r = dict(scenario=scen, level=lev, k=k, cases=len(c), conflict_share=float(c.conflict_share.mean()))
        for s_ in STR:
            r[f"{s_}_med"] = float(c[f"med_{s_}"].median()); r[f"{s_}_p90"] = p90(w, f"e_{s_}")
            r[f"{s_}_fmed"] = float(c[f"fmed_{s_}"].median()); r[f"{s_}_fp90"] = p90(wf, f"f_{s_}") if len(wf) else np.nan
        out.append(r)
    return pd.DataFrame(out)


def Rfun(sd, eps, d=0.0):
    """P(|e| > eps) for ln(1+e) ~ N(d, sd^2); d = a - mu is the offset of the applied correction from the posterior mean."""
    sd = np.asarray(sd, float); e = eps / 100
    with np.errstate(divide="ignore", invalid="ignore"):
        r = norm.cdf((np.log1p(-e) - d) / sd) + norm.sf((np.log1p(e) - d) / sd)
    return np.where(sd > 0, r, 0.0)


def add_risk(CK, WW, TR, CKtrain):
    """Per-window predicted risk for four variants; V_H and the reference base rate from training cases only."""
    tr = CKtrain.set_index(["case", "k"])
    VH = {}
    for (c, k) in CK[["case", "k"]].itertuples(index=False):
        ids = [(i, k) for i in TR[c] if (i, k) in tr.index]
        t = tr.loc[ids] if ids else None
        VH[(c, k)] = dict(vh_plain=max(0.0, float(t.ex_plain.mean())) if t is not None else 0.0,
                          vh_cc=max(0.0, float(t.ex_cc.mean())) if t is not None else 0.0,
                          **{f"ref_plain_{e}": float(t[f"obs_plain_{e}"].mean()) if t is not None else np.nan for e in EPS},
                          **{f"ref_cc_{e}": float(t[f"obs_cc_{e}"].mean()) if t is not None else np.nan for e in EPS})
    V = pd.DataFrame([dict(case=c, k=k, **v) for (c, k), v in VH.items()])
    WW = WW.merge(V, on=["case", "k"], how="left")
    var_cc = np.where(WW.conflict, WW.s2, WW.vpost)
    sds = {"plain": np.sqrt(WW.vpost), "plain_VH": np.sqrt(WW.vpost + WW.vh_plain),
           "cc": np.sqrt(var_cc), "cc_VH": np.sqrt(var_cc + WW.vh_cc)}
    # posterior-consistent risk of the estimator actually applied: when the check fires, a = ln c_hat, and
    # a - theta | y ~ N(a - mu, V_post) with mu = m + w (ln c_hat - m), so the offset is (1 - w)(ln c_hat - m)
    d_post = np.where(WW.conflict, (1 - WW.w) * (WW.lc - WW.m), 0.0)
    for eps in EPS:
        for v, sd in sds.items():
            WW[f"R_{v}_{eps}"] = Rfun(sd, eps)
        WW[f"R_cc_post_{eps}"] = Rfun(np.sqrt(WW.vpost), eps, d_post)
    return WW, V


def risk_metrics(WW, scen, by=("level", "k")):
    out = []
    for key, w in WW.groupby(list(by)):
        for ev in ("rest", "fwd"):
            ww = w if ev == "rest" else w[w.fok]
            if not len(ww): continue
            wt = bal_w(ww); wt = wt / wt.sum()
            for eps in EPS:
                for v in ("plain", "plain_VH", "cc", "cc_VH", "cc_post"):
                    est = "shrink" if v.startswith("plain") else "shrink_cc"
                    err = ww[f"e_{est}"] if ev == "rest" else ww[f"f_{est}"]
                    I = (np.abs(err.values) > eps / 100).astype(float)
                    R = ww[f"R_{v}_{eps}"].values
                    ref = ww[f"ref_{'plain' if est == 'shrink' else 'cc'}_{eps}"].values
                    ok = np.isfinite(ref)
                    r = dict(scenario=scen, **dict(zip(by, key if isinstance(key, tuple) else (key,))), eval=ev, eps_pct=eps, variant=v,
                             cases=ww.case.nunique(), windows=len(ww), pred=float(np.sum(wt * R)), obs=float(np.sum(wt * I)),
                             brier=float(np.sum(wt * (R - I) ** 2)),
                             brier_ref=float(np.sum(wt[ok] * (ref[ok] - I[ok]) ** 2) / wt[ok].sum()) if ok.any() else np.nan)
                    r["bias_pp"] = 100 * (r["pred"] - r["obs"]); r["bss"] = 1 - r["brier"] / r["brier_ref"] if r["brier_ref"] > 0 else np.nan
                    out.append(r)
    return pd.DataFrame(out)


def boundary(CK, k, subset, units_col=("src_site", "tgt_site"), nb=NB):
    d = CK[(CK.k == k) & (CK.level != "L1")].copy()
    d["win"] = (d.med_always < d.med_never).astype(float)
    out = []
    for kind, x in (("oracle", np.log(np.clip(d.abs_lnc, 1e-5, None) / np.sqrt(d.s2))), ("oper", np.log(np.sqrt(d.tau2 / d.s2)))):
        r50, _ = EN.logit_r50(x.values, d.win.values)
        res = dict(subset=subset, k=k, kind=kind, cases=len(d), r50=r50, share_win=float(d.win.mean()),
                   accuracy=float(((np.exp(x) > r50).astype(float) == d.win).mean()))
        for lab, cols in (("site", units_col), ("unit", ("src_unit", "tgt_unit"))):
            if nb == 0: continue
            bs = []
            for wt in EN.unit_bootstrap_weights(d[cols[0]].values, d[cols[1]].values, EN.stream(SEED, "boundary", subset, k, kind, lab), nb):
                if wt.sum() == 0: continue
                rb, _ = EN.logit_r50(x.values, d.win.values, wt)
                if np.isfinite(rb) and rb < 1e3: bs.append(rb)
            res[f"lo_{lab}"], res[f"hi_{lab}"] = np.quantile(bs, [0.025, 0.975]) if len(bs) > 50 else (np.nan, np.nan)
        out.append(res)
    return out


# ---------------------------------------------------------------- scenarios on the main data
MAIN = CS[CS.level != "L1"]
OPEN = CS[(CS.access == "open")]
NOFL = OPEN[~OPEN.flagged]  # R3: open data only (R2 kept the restricted L2 cases here)
CHR = CS[(CS.level == "L2") & (CS.direction == "A->B") & (CS.access == "open")]
SC = {"main": (CS, CS), "open": (OPEN, OPEN), "noflag": (NOFL, NOFL), "chrono": (CHR, CHR)}
RES, ST, RM, BD, WWS = {}, [], [], [], {}
for name, (pool, ev) in SC.items():
    CK, WW, TR = run(pool, ev)
    WW, V = add_risk(CK, WW, TR, CK)
    CK = CK.merge(V, on=["case", "k"], how="left")
    RES[name] = (CK, WW, TR); WWS[name] = WW
    ST.append(strat_table(CK, WW, name))
    RM.append(risk_metrics(WW[WW.level != "L1"], name))
    if name in ("main", "open", "noflag"):
        for k in KS:
            BD += boundary(CK, k, name, nb=NB if k == 14 else 0)
    say(name, "cases", ev.case.nunique(), "windows", len(WW), "%.0f s" % (time.time() - t0))
ST = pd.concat(ST, ignore_index=True); RM = pd.concat(RM, ignore_index=True)

# open-data priors with site-level exclusion (sensitivity)
CKs, WWs, TRs = run(OPEN, OPEN, ks=[14], excl="site")
ST = pd.concat([ST, strat_table(CKs, WWs, "open_siteLSTO")], ignore_index=True)
BD += boundary(CKs, 14, "open_siteLSTO", nb=0)

# pooled calibration bins at k = 14 (case-balanced), per scenario and variant
BINS = [-0.001, 0.01, 0.05, 0.1, 0.2, 0.4, 1.0]
CB = []
for name in ("main", "open"):
    W = WWS[name]; W = W[(W.k == 14) & (W.level != "L1")]
    for eps in EPS:
        for v in ("plain", "cc", "cc_post", "cc_VH"):
            est = "shrink" if v == "plain" else "shrink_cc"
            d = pd.DataFrame({"case": W.case, "R": W[f"R_{v}_{eps}"], "I": (np.abs(W[f"e_{est}"]) > eps / 100).astype(float)})
            d["wt"] = bal_w(d)
            d["bin"] = pd.cut(d.R, BINS)
            for b, g in d.groupby("bin", observed=True):
                CB.append(dict(scenario=name, eps_pct=eps, variant=v, bin=str(b), cases=g.case.nunique(), windows=len(g),
                               weight=float(g.wt.sum()), pred=float(np.average(g.R, weights=g.wt)), obs=float(np.average(g.I, weights=g.wt))))
CB = pd.DataFrame(CB)

# variance decomposition of the shrinkage log error: le = (a - theta) + (theta - theta_rest)
DEC = []
for name in ("main", "open"):
    CK, WW, _ = RES[name]
    W = WW.merge(CK[["case", "k", "ln_true"]], on=["case", "k"])
    W["lerr"] = np.log1p(W.e_shrink); W["acorr"] = W["lerr"] + W.theta_rest
    W["X"] = W["acorr"] - W.ln_true; W["B"] = W.ln_true - W.theta_rest
    for (lev, k), w in W[W.level != "L1"].groupby(["level", "k"]):
        wt = bal_w(w); wt = wt / wt.sum()
        mx, mb = np.sum(wt * w.X), np.sum(wt * w.B)
        DEC.append(dict(scenario=name, level=lev, k=k, mean_X=mx, msq_le=np.sum(wt * w["lerr"] ** 2), vpost=np.sum(wt * w.vpost),
                        var_X=np.sum(wt * (w.X - mx) ** 2), var_B=np.sum(wt * (w.B - mb) ** 2),
                        two_cov=2 * np.sum(wt * (w.X - mx) * (w.B - mb)), corr=float(np.corrcoef(w.X, w.B)[0, 1])))
DEC = pd.DataFrame(DEC)
say("main scenarios done %.0f s" % (time.time() - t0))

# ---------------------------------------------------------------- leave-one-site-out (open data, k = 14)
LO = []
CKo = RES["open"][0]
for s in sorted(set(OPEN[OPEN.level != "L1"].src_site) | set(OPEN[OPEN.level != "L1"].tgt_site)):
    pool = OPEN[(OPEN.src_site != s) & (OPEN.tgt_site != s)]
    CK, WW, TR = run(pool, pool, ks=[14])
    d = CK[CK.level != "L1"].copy(); d["win"] = (d.med_always < d.med_never).astype(float)
    r50, _ = EN.logit_r50(np.log(np.clip(d.abs_lnc, 1e-5, None) / np.sqrt(d.s2)).values, d.win.values)
    r = dict(site_left_out=s, members=SITE_MEMBERS.get(s, s), cases=len(d), r50=r50)
    for lev in ("L2", "L3", "L4"):
        c = CK[CK.level == lev]
        for s_ in ("never", "always", "shrink", "shrink_cc"):
            r[f"{lev}_{s_}"] = float(c[f"med_{s_}"].median()) if len(c) else np.nan
    LO.append(r)
LO = pd.DataFrame(LO)
say("LOSO done %.0f s" % (time.time() - t0))


# ---------------------------------------------------------------- QC sensitivity with the conflict check, open data
def split_years(h):
    d0 = h.day.min()
    return (h[h.day < d0 + pd.Timedelta(days=365)], h[(h.day >= d0 + pd.Timedelta(days=365)) & (h.day < d0 + pd.Timedelta(days=730))])


QR = []
for qc in ("minimal", "base", "strict"):
    UN = C.PVDAQ_MAIN + C.CRH
    H = {s: C.load(s, qc=qc) for s in UN}; PH = {s: C.fit(H[s]) for s in UN}
    SIGq = {s: C.sigma_k(C.daily(H[s], C.predict(PH[s], H[s])), [14]) for s in UN}
    cs, G = [], {}

    def addq(level, src, tgt, P, h, sig):
        g = C.daily(h, C.predict(P, h)); cid = len(cs)
        su = str(src).split(":")[0]
        cs.append(dict(case=cid, level=level, src=str(src), tgt=str(tgt), src_unit=su, tgt_unit=str(tgt), src_site=SITE[su], tgt_site=SITE[str(tgt)],
                       ln_true_scale=np.log(g.E.sum() / g.P.sum()), sig2_k14=sig[14],
                       access="restricted" if (su in RESTR or str(tgt) in RESTR) else "open"))
        G[cid] = g
    for s in UN:
        a, b = split_years(H[s])
        if a.day.nunique() < 200 or b.day.nunique() < 200: continue
        for sh, th, tag in ((a, b, "A->B"), (b, a, "B->A")):
            Ps = C.fit(sh); addq("L2", f"{s}:{tag}", s, Ps, th, C.sigma_k(C.daily(sh, C.predict(Ps, sh)), [14]))
    for s in C.PVDAQ_MAIN:
        for t in UN:
            if s == t: continue
            addq("L5" if t in C.CRH else ("L3" if s in C.RTC and t in C.RTC else "L4"), s, t, PH[s], H[t], SIGq[s])
    cs = pd.DataFrame(cs)
    for subset, sub in (("all", cs), ("open", cs[cs.access == "open"])):
        CK, WW, TR = run(sub, sub, ks=[14], G=G, prof_of=lambda r: None)
        for lev in ("L2", "L3", "L4", "L5"):
            c = CK[CK.level == lev]; w = WW[WW.level == lev]
            if not len(c): continue
            r = dict(qc=qc, subset=subset, level=lev, cases=len(c))
            for s_ in ("never", "always", "shrink", "shrink_cc"):
                r[f"{s_}_med"] = float(c[f"med_{s_}"].median()); r[f"{s_}_p90"] = p90(w, f"e_{s_}")
            QR.append(r)
        d = CK.copy(); d["win"] = (d.med_always < d.med_never).astype(float)
        r50, _ = EN.logit_r50(np.log(np.clip(d.abs_lnc, 1e-5, None) / np.sqrt(d.s2)).values, d.win.values)
        QR.append(dict(qc=qc, subset=subset, level="r50_oracle", cases=len(d), never_med=r50))
    say("QC", qc, "%.0f s" % (time.time() - t0))
QR = pd.DataFrame(QR)

# ---------------------------------------------------------------- external hold-out with open priors (as p07, frozen rules)
OPEN_CK = RES["open"][0]
PRIOR_EXT = {"L2x": (float(OPEN[OPEN.level == "L2"].ln_true_scale.mean()), float(OPEN[OPEN.level == "L2"].ln_true_scale.var())),
             "L4x": (float(OPEN[OPEN.level == "L4"].ln_true_scale.mean()), float(OPEN[OPEN.level == "L4"].ln_true_scale.var()))}
PRIOR_R1 = {"L2x": (float(CS[CS.level == "L2"].ln_true_scale.mean()), float(CS[CS.level == "L2"].ln_true_scale.var()))}
say("external priors open:", PRIOR_EXT, "R1 L2 prior:", PRIOR_R1)
TBo = pd.DataFrame([b for b in BD if b["subset"] == "open" and b["kind"] == "oracle"]).set_index("k").r50.to_dict()


def load_ext(sid):
    m = ME[str(sid)]
    std = int(round(-m["lon"] / 15.0))
    shift = std - int(m["utc_shift_h"]) if abs(std - int(m["utc_shift_h"])) == 1 else 0
    if not shift:
        return C.load(sid, ext=True), 0
    raw = pd.read_csv(C.hourly_path(sid, True), index_col=0, parse_dates=True)
    raw.index = raw.index + pd.Timedelta(hours=shift)
    tmp = os.path.join(C.DATA, "pvdaq_ext", f"hourly_{sid}_std.csv"); raw.to_csv(tmp)
    bak = C.hourly_path
    C.hourly_path = lambda s, e=False, _t=tmp: _t if (s == sid and e) else bak(s, e)
    h = C.load(sid, ext=True); C.hourly_path = bak
    return h, shift


HX, SH = {}, {}
for s in EXT_USED:
    HX[s], SH[s] = load_ext(s)
SRC, SIG = {}, {}
for s in C.PVDAQ_MAIN:
    h = C.load(s); P = C.fit(h); SRC[s] = P; SIG[s] = C.sigma_k(C.daily(h, C.predict(P, h)), KS)
xc, GX, XPROF, L2X = [], {}, {}, []
for t, h in HX.items():
    for s in C.PVDAQ_MAIN:
        cid = 10000 + len(xc); g = C.daily(h, C.predict(SRC[s], h)); GX[cid] = g; XPROF[cid] = PROF[str(s)]
        xc.append(dict(case=cid, level="L4x", src=str(s), tgt=str(t), src_unit=str(s), tgt_unit=str(t), src_site=SITE[str(s)], tgt_site=SITE[str(t)],
                       ln_true_scale=float(np.log(g.E.sum() / g.P.sum())), **{f"sig2_k{k}": SIG[s][k] for k in KS}, direction="", access="open",
                       flagged=s in C.FLAGGED, n_days=len(g)))
    tm_share = float(h.tmod.notna().mean())
    hh = h.dropna(subset=["tmod"]); hh = hh[hh.tmod.between(-30, 90)]
    a, b = split_years(hh) if len(hh) else (hh, hh)
    na, nb_ = (a.day.nunique(), b.day.nunique()) if len(hh) else (0, 0)
    L2X.append(dict(unit=t, site=SITE[str(t)], tmod_share=tm_share, days_year_A=na, days_year_B=nb_,
                    L2x_used=bool(tm_share > 0.8 and na >= 200 and nb_ >= 200)))
    if tm_share > 0.8 and na >= 200 and nb_ >= 200:
        for sh, th, tag in ((a, b, "A->B"), (b, a, "B->A")):
            Ps = C.fit(sh); sg = C.sigma_k(C.daily(sh, C.predict(Ps, sh)), KS)
            cid = 10000 + len(xc); g = C.daily(th, C.predict(Ps, th)); GX[cid] = g
            XPROF[cid] = EN.month_profile(C.daily(sh, C.predict(Ps, sh)))
            xc.append(dict(case=cid, level="L2x", src=f"{t}:{tag}", tgt=str(t), src_unit=str(t), tgt_unit=str(t), src_site=SITE[str(t)],
                           tgt_site=SITE[str(t)], ln_true_scale=float(np.log(g.E.sum() / g.P.sum())), **{f"sig2_k{k}": sg[k] for k in KS},
                           direction=tag, access="open", flagged=False, n_days=len(g)))
XC = pd.DataFrame(xc); L2X = pd.DataFrame(L2X)
say("external cases", len(XC), "%.0f s" % (time.time() - t0))

# priors frozen from the open main fleet: pool with mapped level names; training ids for V_H = all open main cases of the level
POOLX = pd.concat([OPEN[OPEN.level == "L2"].assign(level="L2x"), OPEN[OPEN.level == "L4"].assign(level="L4x")])
POOLX = POOLX.assign(src_unit="m" + POOLX.src_unit, tgt_unit="m" + POOLX.tgt_unit)  # never excluded: different systems
CKx, WWx, TRx = run(POOLX, XC, G=GX, prof_of=lambda r: XPROF[r.case])
CKtr = OPEN_CK.copy()
TRx = {c: (OPEN[OPEN.level == ("L2" if lev == "L2x" else "L4")].case.values) for c, lev in zip(XC.case, XC.level)}
WWx, Vx = add_risk(CKx, WWx, TRx, CKtr)
CKx = CKx.merge(Vx, on=["case", "k"], how="left")
STx = strat_table(CKx, WWx, "external_openprior")
RMx = risk_metrics(WWx, "external_openprior")
# frozen rule accuracy and bootstrap CIs at k = 14 (site and unit clusters)
EXB = []
for lev in ("L2x", "L4x"):
    for k in KS:
        c = CKx[(CKx.level == lev) & (CKx.k == k)]
        win = (c.med_always < c.med_never).astype(float); ratio = c.abs_lnc / np.sqrt(c.s2)
        r = dict(level=lev, k=k, cases=len(c), targets=c.tgt_unit.nunique(), target_sites=c.tgt_site.nunique(), share_win=float(win.mean()),
                 frozen_r50_open=TBo[k], frozen_rule_accuracy=float(((ratio > TBo[k]).astype(float) == win).mean()))
        if k == 14:
            for s_ in ("never", "always", "shrink", "shrink_cc"):
                for lab, cols in (("site", ("src_site", "tgt_site")), ("unit", ("src_unit", "tgt_unit"))):
                    vals = [EN.wmedian(c[f"med_{s_}"].values, wt) for wt in EN.unit_bootstrap_weights(c[cols[0]].values, c[cols[1]].values, EN.stream(SEED, "external", lev, k, s_, lab), NB) if wt.sum() > 0]
                    r[f"{s_}_lo_{lab}"], r[f"{s_}_hi_{lab}"] = np.quantile(vals, [0.025, 0.975])
        EXB.append(r)
EXB = pd.DataFrame(EXB)
# external coverage (same definition as Table S2)
XCOV = []
for s, h in HX.items():
    d0, d1 = h.index.min().normalize(), h.index.max().normalize() + pd.Timedelta(hours=23)
    dl = C.daylight_hours(s, d0, d1, ext=True)
    XCOV.append(dict(unit=s, site=SITE[str(s)], first=str(d0.date()), last=str(d1.date()), valid_hours=len(h), daylight_hours=dl,
                     coverage=len(h) / dl, valid_days=h.day.nunique()))
XCOV = pd.DataFrame(XCOV)
say("external done %.0f s" % (time.time() - t0))

# ---------------------------------------------------------------- R2 CORE: open data L1-L4 (open priors); restricted case study
# (CRH same-unit = L2r, temperate->tropical = L5) evaluated with priors from open data only; data flow open -> restricted.
RL2 = CS[(CS.level == "L2") & (CS.access == "restricted")].assign(level="L2r")
EVC = pd.concat([OPEN, RL2, CS[CS.level == "L5"]], ignore_index=True)
CKc, WWc, TRc = run(OPEN, EVC)
WWc, Vc = add_risk(CKc, WWc, TRc, CKc)
CKc = CKc.merge(Vc, on=["case", "k"], how="left")


def core_table(CK, WW, tag, nb=NB):
    T = strat_table(CK, WW, tag)
    no = WW[WW.offset % WW.k == 0]
    nm = no.groupby(["level", "k", "case"])[[f"e_{s}" for s in STR]].agg(lambda x: np.median(np.abs(x))).groupby(["level", "k"]).median()
    for s_ in STR:
        T[f"{s_}_nmed"] = [float(nm.loc[(l, k), f"e_{s_}"]) if (l, k) in nm.index else np.nan for l, k in zip(T.level, T.k)]
    T["median_w"] = [float(WW[(WW.level == l) & (WW.k == k)].groupby("case").w.first().median()) for l, k in zip(T.level, T.k)]
    for s_ in STR:
        for lab in ("lo", "hi"):
            T[f"{s_}_{lab}"] = np.nan
    if nb:
        for i, r in T.iterrows():
            if r.k not in (14, 60): continue
            c = CK[(CK.level == r.level) & (CK.k == r.k)]
            if len(c) < 2: continue
            W8 = list(EN.unit_bootstrap_weights(c.src_site.values, c.tgt_site.values, EN.stream(SEED, "strat", tag, r.level, r.k), nb))
            for s_ in STR:
                x = c[f"med_{s_}"].values
                if not np.isfinite(x).all(): continue
                vals = [EN.wmedian(x, wt) for wt in W8 if wt.sum() > 0]
                T.loc[i, f"{s_}_lo"], T.loc[i, f"{s_}_hi"] = np.quantile(vals, [0.025, 0.975])
    return T


T3c = core_table(CKc, WWc, "core")
RMc = risk_metrics(WWc[WWc.level != "L1"], "core")


def zero_shot(cs):
    NAMES = {"L1": "Laboratory to field (module)", "L2": "Same unit, next year", "L3": "Same hardware, other climate",
             "L4": "Across systems", "L5": "Temperate to tropical rooftop*", "L2r": "Same unit, next year (tropical)*"}
    out = []
    for L in ["L1", "L2", "L3", "L4", "L5", "L2r"]:
        c = cs[cs.level == L]
        if not len(c): continue
        a = c.e0.abs()
        out.append(dict(level=L, name=NAMES[L], cases=len(c), targets=c.tgt.nunique(), median_abs_e0=a.median(), q25=a.quantile(.25),
                        q75=a.quantile(.75), max_abs_e0=a.max(), median_abs_scale=np.abs(np.exp(c.ln_true_scale) - 1).median(),
                        median_seasonal_sd=c.seasonal_sd.median(), median_tm_rmse=c.tm_rmse.median()))
    return pd.DataFrame(out)


T2c = zero_shot(EVC)
# no flagged units, priors refitted without them (core design)
OPNF = OPEN[~OPEN.flagged]
EVN = pd.concat([OPNF, RL2[~RL2.flagged], CS[(CS.level == "L5") & ~CS.flagged]], ignore_index=True)
CKn, WWn, TRn = run(OPNF, EVN)
WWn, Vn = add_risk(CKn, WWn, TRn, CKn)
T3cn = core_table(CKn, WWn, "core_noflag", nb=0)
RMcn = risk_metrics(WWn[WWn.level != "L1"], "core_noflag")
T2cn = zero_shot(EVN)
# variance decomposition on the core design
DECc = []
Wd = WWc.merge(CKc[["case", "k", "ln_true"]], on=["case", "k"])
Wd["lerr"] = np.log1p(Wd.e_shrink); Wd["X"] = Wd["lerr"] + Wd.theta_rest - Wd.ln_true; Wd["B"] = Wd.ln_true - Wd.theta_rest
for (lev, k), w in Wd[Wd.level != "L1"].groupby(["level", "k"]):
    wt = bal_w(w); wt = wt / wt.sum()
    mx, mb = np.sum(wt * w.X), np.sum(wt * w.B)
    ml = np.sum(wt * w["lerr"])
    DECc.append(dict(level=lev, k=k, mean_X=mx, mean_B=mb, mean_le=ml, var_le=np.sum(wt * (w["lerr"] - ml) ** 2),
                     msq_le=np.sum(wt * w["lerr"] ** 2), vpost=np.sum(wt * w.vpost),
                     var_X=np.sum(wt * (w.X - mx) ** 2), var_B=np.sum(wt * (w.B - mb) ** 2),
                     two_cov=2 * np.sum(wt * (w.X - mx) * (w.B - mb)), corr=float(np.corrcoef(w.X, w.B)[0, 1])))
DECc = pd.DataFrame(DECc)

# ---------------------------------------------------------------- R3 additions
# (a) prior schemes on the core design: leave-one-target-out vs leave-source-and-target-out (LSTO = core)
CKt, WWt, _ = run(OPEN, EVC, excl="tgt")
PSc = []
for (lev, k), c in CKc.groupby(["level", "k"]):
    t = CKt[(CKt.level == lev) & (CKt.k == k)]
    PSc.append(dict(level=lev, k=k, cases=len(c), lsto_shrink=c.med_shrink.median(), loto_shrink=t.med_shrink.median(),
                    lsto_cc=c.med_shrink_cc.median(), loto_cc=t.med_shrink_cc.median()))
PSc = pd.DataFrame(PSc)


# (b) paired site-cluster bootstrap of per-case differences in case-median error (strategy A minus strategy B)
PAIRS = [("always", "never"), ("shrink", "never"), ("shrink_cc", "never"), ("shrink_cc", "always"), ("shrink_cc", "shrink")]


def paired(CK, tag, levels, ks, pre="med", nb=NB):
    out = []
    for lev in levels:
        for k in ks:
            c = CK[(CK.level == lev) & (CK.k == k)]
            if not len(c): continue
            nsite = len(set(c.src_site) | set(c.tgt_site))
            W8 = list(EN.unit_bootstrap_weights(c.src_site.values, c.tgt_site.values, EN.stream(SEED, "paired", tag, lev, k), nb)) if nsite >= 3 else []
            for a, b in PAIRS:
                d = (c[f"{pre}_{a}"] - c[f"{pre}_{b}"]).values
                ok = np.isfinite(d)
                r = dict(design=tag, level=lev, k=k, cases=int(ok.sum()), sites=nsite, a=a, b=b, med_diff=float(np.median(d[ok])),
                         mean_diff=float(np.mean(d[ok])), share_a_better=float(np.mean(d[ok] < 0)), lo=np.nan, hi=np.nan,
                         mean_lo=np.nan, mean_hi=np.nan)
                if W8:
                    vm = [EN.wmedian(d[ok], wt[ok]) for wt in W8 if wt[ok].sum() > 0]
                    va = [np.average(d[ok], weights=wt[ok]) for wt in W8 if wt[ok].sum() > 0]
                    r["lo"], r["hi"] = np.quantile(vm, [0.025, 0.975]); r["mean_lo"], r["mean_hi"] = np.quantile(va, [0.025, 0.975])
                out.append(r)
    return out


PB = paired(CKc, "core", ["L2", "L3", "L4", "L2r", "L5"], [3, 14, 60])
PB += paired(RES["chrono"][0], "chrono_fwd", ["L2"], [14], pre="fmed")
PB += paired(CKx, "external", ["L2x", "L4x"], [14])
MAIN_SITES = {SITE[str(u)] for u in C.PVDAQ_MAIN}
CKxs = CKx[~CKx.tgt_site.isin(MAIN_SITES)]
PB += paired(CKxs, "external_no_shared_site", ["L2x", "L4x"], [14])
PB = pd.DataFrame(PB)

# (c) external hold-out without every target that shares a physical site with the main fleet
WWxs = WWx[WWx.case.isin(CKxs.case)]
STxs = strat_table(CKxs, WWxs, "external_no_shared_site")
STxs["targets"] = STxs.apply(lambda r: CKxs[(CKxs.level == r.level) & (CKxs.k == r.k)].tgt_unit.nunique(), axis=1)
RMxs = risk_metrics(WWxs, "external_no_shared_site")
say("excluded shared-site targets:", sorted(set(CKx.tgt_unit) - set(CKxs.tgt_unit)))
say(STxs[STxs.k == 14][["level", "cases", "targets", "never_med", "always_med", "shrink_med", "shrink_cc_med", "never_p90", "always_p90", "shrink_cc_p90"]].round(4).to_string(index=False))
say(PB[PB.k == 14].round(4).to_string(index=False))
# external table in the R1 format (open priors, site-cluster CIs)
EXc = STx.drop(columns=["scenario"]).copy()
e0 = XC.assign(e0=lambda d: np.exp(-d.ln_true_scale) - 1).groupby("level").e0.apply(lambda s: s.abs().median())
EXc["e0_med"] = EXc.level.map(e0)
EXc = EXc.merge(EXB[["level", "k", "targets", "target_sites", "share_win", "frozen_r50_open", "frozen_rule_accuracy"]
                    + [c for c in EXB.columns if c.endswith("_site")]], on=["level", "k"], how="left")
for s_ in ("never", "always", "shrink", "shrink_cc"):
    EXc[f"{s_}_lo"] = EXc.pop(f"{s_}_lo_site"); EXc[f"{s_}_hi"] = EXc.pop(f"{s_}_hi_site")
EXc["frozen_r50"] = EXc.pop("frozen_r50_open")
rr = RMx[(RMx["eval"] == "rest") & (RMx.eps_pct == 5) & (RMx.variant == "plain")].set_index(["level", "k"])
EXc["risk_pred_5"] = [float(rr.loc[(l, k), "pred"]) for l, k in zip(EXc.level, EXc.k)]
EXc["risk_obs_5"] = [float(rr.loc[(l, k), "obs"]) for l, k in zip(EXc.level, EXc.k)]
refit = []
for l, k in zip(EXc.level, EXc.k):
    c = CKx[(CKx.level == l) & (CKx.k == k)]; win = (c.med_always < c.med_never).astype(float)
    refit.append(EN.logit_r50(np.log(np.clip(c.abs_lnc / np.sqrt(c.s2), 1e-5, None)).values, win.values)[0] if 0 < win.mean() < 1 else np.nan)
EXc["refit_r50"] = refit
say("core done %.0f s" % (time.time() - t0))

# ---------------------------------------------------------------- manifest
man = pd.concat([CS.assign(set="main")[["set", "case", "level", "src", "tgt", "src_site", "tgt_site", "direction", "access", "flagged", "n_days"]],
                 XC.assign(set="external")[["set", "case", "level", "src", "tgt", "src_site", "tgt_site", "direction", "access", "flagged", "n_days"]]],
                ignore_index=True)
man.loc[man.level == "L1", ["src_site", "tgt_site"]] = ["lab", "T13"]
cnt = man.pivot_table(index="level", columns="access", values="case", aggfunc="count", fill_value=0)
say(cnt.to_string()); say("totals", cnt.sum().to_dict())

# ---------------------------------------------------------------- write
T = C.TAB
man.to_csv(os.path.join(T, "r2_case_manifest.csv"), index=False)
ST.to_csv(os.path.join(T, "r2_strategies.csv"), index=False)
pd.concat([RM, RMx]).to_csv(os.path.join(T, "r2_risk_metrics.csv"), index=False)
pd.DataFrame(BD).to_csv(os.path.join(T, "r2_boundary.csv"), index=False)
CB.to_csv(os.path.join(T, "r2_risk_bins_k14.csv"), index=False)
DEC.to_csv(os.path.join(T, "r2_variance_decomposition.csv"), index=False)
LO.to_csv(os.path.join(T, "r2_leave_one_site_out.csv"), index=False)
QR.to_csv(os.path.join(T, "r2_qc_conflict.csv"), index=False)
STx.to_csv(os.path.join(T, "r2_external_strategies.csv"), index=False)
EXB.to_csv(os.path.join(T, "r2_external_boot.csv"), index=False)
L2X.to_csv(os.path.join(T, "r2_external_L2x_eligibility.csv"), index=False)
XCOV.to_csv(os.path.join(T, "r2_external_coverage.csv"), index=False)
SITE_MEMBERS.rename("units").to_csv(os.path.join(T, "r2_sites.csv"))
T3c.to_csv(os.path.join(T, "r2_core_table3.csv"), index=False)
T3cn.to_csv(os.path.join(T, "r2_core_table3_noflag.csv"), index=False)
pd.concat([RMc, RMcn]).to_csv(os.path.join(T, "r2_core_risk.csv"), index=False)
T2c.to_csv(os.path.join(T, "r2_core_table2.csv"), index=False)
T2cn.to_csv(os.path.join(T, "r2_core_table2_noflag.csv"), index=False)
DECc.to_csv(os.path.join(T, "r2_core_variance_decomposition.csv"), index=False)
EXc.to_csv(os.path.join(T, "r2_external_table.csv"), index=False)
PSc.to_csv(os.path.join(T, "r3_prior_schemes_core.csv"), index=False)
PB.to_csv(os.path.join(T, "r3_paired_bootstrap.csv"), index=False)
STxs.to_csv(os.path.join(T, "r3_external_no_shared_site.csv"), index=False)
RMxs.to_csv(os.path.join(T, "r3_external_no_shared_site_risk.csv"), index=False)
CKc.to_csv(os.path.join(C.WORK, "r2_case_k_core.csv"), index=False)
WWc.to_parquet(os.path.join(C.WORK, "r2_windows_core.parquet"), index=False)
for name, (CK, WW, TR) in RES.items():
    CK.to_csv(os.path.join(C.WORK, f"r2_case_k_{name}.csv"), index=False)
CKx.to_csv(os.path.join(C.WORK, "r2_case_k_external.csv"), index=False)

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 80)
k14 = ST[ST.k == 14]
say(k14[["scenario", "level", "cases", "never_med", "always_med", "shrink_med", "shrink_cc_med", "never_p90", "always_p90", "shrink_p90",
         "shrink_cc_p90", "shrink_fp90", "shrink_cc_fp90", "always_fmed", "never_fmed", "shrink_cc_fmed", "seasonal_med"]].round(4).to_string(index=False))
say(pd.DataFrame(BD).round(3).to_string(index=False))
say(RM[(RM.eval == "rest") & (RM.eps_pct == 5)].pivot_table(index=["scenario", "level", "k"], columns="variant", values=["pred", "obs"]).round(3).to_string())
say(RMx[(RMx.eval == "rest") & (RMx.eps_pct == 5)][["level", "k", "variant", "pred", "obs", "brier", "brier_ref", "bss"]].round(3).to_string(index=False))
say(DEC[DEC.scenario == "open"].round(5).to_string(index=False))
say(LO.round(4).to_string(index=False))
say(QR.round(4).to_string(index=False))
say(STx[["level", "k", "cases", "never_med", "always_med", "shrink_med", "shrink_cc_med", "seasonal_med", "shrink_cc_p90", "always_p90"]].round(4).to_string(index=False))
say(EXB.round(4).to_string(index=False)); say(L2X.to_string(index=False)); say(XCOV.round(3).to_string(index=False))
say(CB.round(3).to_string(index=False))
say("done %.0f s" % (time.time() - t0))
open(os.path.join(C.WORK, "p09_log.txt"), "w", encoding="utf-8").write("\n".join(LOG))
