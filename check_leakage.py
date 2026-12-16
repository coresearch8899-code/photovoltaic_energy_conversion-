"""R5 leakage check: re-derive every prior from the saved case tables and test the information flow.

Checks (all from work/ files written by p09_r2.py; runs in full and in open-only mode):
  1. L2-L4 priors (m, tau2) equal mean/var of ln c over open cases of the same level that share neither the source
     nor the target unit (LSTO); the case's own ln c and every restricted case are absent from the pool.
  2. L2r prior = all open L2 cases; L5 prior = all open L4 cases (no tropical information).
  3. External L2x/L4x priors = all open L2/L4 cases of the main fleet (frozen; no external case enters).
  4. Window noise sigma_k^2 is source-only: identical for every case with the same source model and k.
  5. Decision-boundary fit uses the open L2-L4 cases only (106) and no restricted or external case.
Writes tables(_open)/r5_leakage_check.csv and exits 1 on any failure.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ecgb_core as C

ck = pd.read_csv(os.path.join(C.WORK, "r2_case_k_core.csv"))
ek_f = os.path.join(C.WORK, "r2_case_k_external.csv")
ek = pd.read_csv(ek_f) if os.path.exists(ek_f) else None
man = pd.read_csv(os.path.join(C.TAB, "r2_case_manifest.csv"))
acc = man.set_index("case").access.to_dict()
ck["access"] = ck.case.map(acc)
res = []


def add(check, n, fails, detail=""):
    res.append(dict(check=check, items=n, failures=fails, passed=fails == 0, detail=detail))


one = ck[ck.k == 14].drop_duplicates("case")
pool = one[one.access == "open"]
# 1 LSTO priors
nf, n, maxd = 0, 0, 0.0
for _, r in one[one.level.isin(["L2", "L3", "L4"])].iterrows():
    bad = {r.src_unit, r.tgt_unit}
    o = pool[(pool.level == r.level) & ~pool.src_unit.isin(bad) & ~pool.tgt_unit.isin(bad)]
    d = max(abs(o.ln_true.mean() - r.m), abs(o.ln_true.var() - r.tau2))
    ok = d < 1e-10 and r.case not in set(o.case) and (o.access == "open").all()
    n += 1; nf += (not ok); maxd = max(maxd, d)
add("LSTO priors L2-L4 (open pool, own case and shared units excluded)", n, nf, f"max |diff| {maxd:.1e}")
# 2 restricted levels
for L, src in (("L2r", "L2"), ("L5", "L4")):
    c = one[one.level == L]
    if not len(c):
        add(f"{L} prior from open {src}", 0, 0, "level absent (open-only mode)"); continue
    o = pool[pool.level == src]
    d = float(np.max(np.abs(np.r_[c.m - o.ln_true.mean(), c.tau2 - o.ln_true.var()])))
    add(f"{L} prior = all open {src} cases", len(c), int(d > 1e-10), f"max |diff| {d:.1e}; pool {len(o)} open cases")
# 3 external priors
if ek is not None:
    e1 = ek[ek.k == 14].drop_duplicates("case")
    for L, src in (("L2x", "L2"), ("L4x", "L4")):
        c = e1[e1.level == L]; o = pool[pool.level == src]
        d = float(np.max(np.abs(np.r_[c.m - o.ln_true.mean(), c.tau2 - o.ln_true.var()])))
        add(f"{L} prior frozen = all open {src} cases", len(c), int(d > 1e-10), f"max |diff| {d:.1e}")
# 4 source-only noise
for L in ("L3", "L4", "L5"):
    c = ck[ck.level == L]
    if not len(c): continue
    spread = c.groupby(["src_unit", "k"]).s2.agg(lambda s: s.max() - s.min())
    add(f"{L}: sigma_k^2 identical for all targets of a source", len(spread), int((spread > 1e-12).sum()), f"max spread {spread.max():.1e}")
# 5 boundary subset
bd = pd.read_csv(os.path.join(C.TAB, "r2_boundary.csv"))
nb = int(bd[(bd.subset == "open") & (bd.k == 14) & (bd.kind == "oracle")].cases.iloc[0])
nopen = int(((man.level.isin(["L2", "L3", "L4"])) & (man.access == "open")).sum())
add("boundary fit on open L2-L4 cases only", nb, int(nb != nopen), f"fit cases {nb}, open L2-L4 cases {nopen}")

out = pd.DataFrame(res)
out.to_csv(os.path.join(C.TAB, "r5_leakage_check.csv"), index=False)
print(out.to_string(index=False))
sys.exit(0 if out.passed.all() else 1)
