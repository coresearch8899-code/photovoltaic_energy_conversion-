"""Compare an open-only run (tables_open/) with the reported full-run tables (tables/) on every open-data row.

Point estimates (medians, p90, risks, Brier scores, r50, accuracies, decomposition terms, paired differences) must agree
to rounding (|diff| <= 1e-9 + 1e-7 |value|). Bootstrap interval limits are drawn from one random stream whose use
depends on how many resamples were drawn before (fewer when the restricted levels are absent), so they are compared
as Monte Carlo replicates: the report gives their largest difference relative to the interval width.
Output: tables_open/open_reproduction_report.csv and a summary on screen; exit code 1 if any point estimate differs.
"""
import os, re, sys
import numpy as np, pandas as pd

import argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--pub", default=os.path.join(ROOT, "tables")); ap.add_argument("--cmp", default=os.path.join(ROOT, "tables_open"))
ap.add_argument("--out", default=None)
ap.add_argument("--strict-intervals", action="store_true",
                help="R6: bootstrap streams are per analysis (EN.stream), so interval limits must also be identical")
ap.add_argument("--all-rows", action="store_true", help="compare every row (e.g. R5 snapshot vs R6 full run)")
ap.add_argument("--skip-l1", action="store_true",
                help="run without the Task 13 files (run_open_analysis.py --no-l1): L1 rows are not compared")
A_ = ap.parse_args()
PUB, OPN = A_.pub, A_.cmp
OPEN_LV = {"L1", "L2", "L3", "L4", "L2x", "L4x"} - ({"L1"} if A_.skip_l1 else set())
lv = (lambda d: d.level == d.level) if A_.all_rows else (lambda d: d.level.isin(OPEN_LV))
SPEC = {
    "r2_core_table2.csv": (["level"], lv),
    "r2_core_table3.csv": (["level", "k"], lv),
    "r2_core_table3_noflag.csv": (["level", "k"], lv),
    "r2_core_risk.csv": (["scenario", "level", "k", "eval", "eps_pct", "variant"], lv),
    "r2_core_variance_decomposition.csv": (["level", "k"], lv),
    "r2_boundary.csv": (["subset", "k", "kind"], lambda d: d.subset.isin(["open", "noflag", "open_siteLSTO"])),
    "r2_strategies.csv": (["scenario", "level", "k"], lambda d: d.scenario.isin(["open", "noflag", "chrono", "open_siteLSTO"])),
    "r2_risk_metrics.csv": (["scenario", "level", "k", "eval", "eps_pct", "variant"],
                            lambda d: d.scenario.isin(["open", "noflag", "chrono", "external_openprior"])),
    "r2_risk_bins_k14.csv": (["scenario", "eps_pct", "variant", "bin"], lambda d: d.scenario == "open"),
    "r2_variance_decomposition.csv": (["scenario", "level", "k"], lambda d: d.scenario == "open"),
    "r2_leave_one_site_out.csv": (["site_left_out"], None),
    "r2_qc_conflict.csv": (["qc", "subset", "level"], lambda d: d.subset == "open"),
    "r2_external_strategies.csv": (["scenario", "level", "k"], None),
    "r2_external_boot.csv": (["level", "k"], None),
    "r2_external_table.csv": (["level", "k"], None),
    "r2_external_L2x_eligibility.csv": (["unit"], None),
    "r2_external_coverage.csv": (["unit"], None),
    "r3_paired_bootstrap.csv": (["design", "level", "k", "a", "b"], lv),
    "r3_paired_tail.csv": (["level", "k", "a", "b"], lv),
    "r3_external_no_shared_site.csv": (["level", "k"], None),
    "r3_external_no_shared_site_risk.csv": (["scenario", "level", "k", "eval", "eps_pct", "variant"], None),
    "r3_prior_schemes_core.csv": (["level", "k"], lv),
    "rev_thermal_exact.csv": (["level", "src", "tgt"], None),
    "rev_coverage.csv": (["unit"], lambda d: d.unit.astype(int) < 9000),
}
if A_.all_rows:
    SPEC = {f: (k, None) for f, (k, _) in SPEC.items()}
IV = re.compile(r"(^|_)(lo|hi)(_|$)")
rep, bad = [], 0
for f, (keys, sel) in SPEC.items():
    pa, po = os.path.join(PUB, f), os.path.join(OPN, f)
    if not os.path.exists(po):
        rep.append(dict(table=f, column="(file)", kind="missing in open run", n=0, max_abs=np.nan, max_rel_width=np.nan, ok=False)); bad += 1
        continue
    A, B = pd.read_csv(pa), pd.read_csv(po)
    if sel is not None:
        A, B = A[sel(A)], B[sel(B)]
    if A_.skip_l1 and "level" in A.columns:
        A, B = A[A.level != "L1"], B[B.level != "L1"]
    for d in (A, B):
        for k in keys:
            d[k] = d[k].astype(str)
    M = A.merge(B, on=keys, how="outer", suffixes=("_pub", "_open"), indicator=True)
    miss = int((M._merge != "both").sum())
    rep.append(dict(table=f, column="(rows)", kind="row match", n=len(M), max_abs=float(miss), max_rel_width=np.nan, ok=miss == 0))
    bad += miss > 0
    M = M[M._merge == "both"]
    for c in A.columns:
        if c in keys or c not in B.columns or not np.issubdtype(A[c].dtype, np.number):
            continue
        x, y = M[f"{c}_pub"].astype(float).values, M[f"{c}_open"].astype(float).values
        both_nan = np.isnan(x) & np.isnan(y)
        d = np.where(both_nan, 0.0, np.abs(x - y))
        if IV.search(c):
            # width of the matching interval (lo/hi pair) for scale
            pair = c.replace("_lo", "_hi").replace("lo_", "hi_") if "lo" in c else c.replace("_hi", "_lo").replace("hi_", "lo_")
            w = np.abs(M[f"{c}_pub"].astype(float).values - M[f"{pair}_pub"].astype(float).values) if f"{pair}_pub" in M else np.full(len(M), np.nan)
            rel = np.nanmax(d / np.where(w > 0, w, np.nan)) if np.isfinite(d / np.where(w > 0, w, np.nan)).any() else np.nan
            ok_iv = bool(np.all(both_nan | (d <= 1e-9 + 1e-7 * np.abs(x)))) if A_.strict_intervals else True
            rep.append(dict(table=f, column=c, kind="interval (exact)" if A_.strict_intervals else "interval (Monte Carlo)",
                            n=len(M), max_abs=float(np.nanmax(d)) if len(d) else 0, max_rel_width=float(rel), ok=ok_iv))
            bad += not ok_iv
        else:
            ok = bool(np.all(both_nan | (d <= 1e-9 + 1e-7 * np.abs(x))))
            rep.append(dict(table=f, column=c, kind="point", n=len(M), max_abs=float(np.nanmax(d)) if len(d) else 0, max_rel_width=np.nan, ok=ok))
            bad += not ok
R = pd.DataFrame(rep)
R.to_csv(A_.out or os.path.join(OPN, "open_reproduction_report.csv"), index=False)
pt = R[R.kind == "point"]; iv = R[R.kind.str.startswith("interval")]; rows = R[R.kind == "row match"]
print(f"tables compared: {len(SPEC)}; rows matched: {int(rows.n.sum() - rows.max_abs.sum())}/{int(rows.n.sum())}")
print(f"point-estimate columns: {len(pt)}, identical: {int(pt.ok.sum())}; largest difference {pt.max_abs.max():.2e}")
print(f"interval columns: {len(iv)}, largest difference {iv.max_abs.max():.4f} (abs), "
      f"{iv.max_rel_width.max():.2f} of the interval width; median {iv.max_rel_width.median():.2f}")
if bad:
    print("DIFFERENCES:"); print(R[~R.ok].to_string(index=False))
sys.exit(1 if bad else 0)
