"""Run the complete open-data analysis of ECGB and check it against the reported tables in results/.

Usage (from the repository root, after placing the open data in data/ - see README):
    python run_open_analysis.py             # preflight, full open-only chain, checks
    python run_open_analysis.py --checks    # preflight and checks only (tables_open/ already present)
    python run_open_analysis.py --no-l1     # without the IEA PVPS Task 13 files: the laboratory-to-field case (L1)
                                            # is omitted and the 204 PVDAQ cases are run and compared
    python run_open_analysis.py --preflight # preflight only

The restricted Chiang Rai data are never needed: when data_restricted/crh/ is absent, ecgb_core switches to open-only
mode and writes to work_open/, tables_open/ and figures_open/. Exit code 0 only if the preflight and every check pass.
"""
import hashlib, importlib.metadata as md, os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
SCR = os.path.join(ROOT, "scripts")
DATA = os.path.join(ROOT, "data")
NO_L1 = "--no-l1" in sys.argv
CHAIN = ["p02_experiments.py", "p06_thermal_qc.py", "p09_r2.py", "p11_paired_tail.py"]
CHECKS = [["check_leakage.py"],
          ["check_bootstrap_weights.py"],
          ["check_open_reproduction.py", "--pub", os.path.join(ROOT, "results"),
           "--cmp", os.path.join(ROOT, "tables_open"), "--strict-intervals"] + (["--skip-l1"] if NO_L1 else [])]
PY_TESTED = (3, 13)
INSTALL = "python -m pip install -r requirements.txt"


def preflight():
    """Check Python, packages, input files and checksums before the long run. Returns the list of errors."""
    err, warn = [], []
    # Python
    v = sys.version_info
    if v < (3, 11):
        err.append(f"Python {v.major}.{v.minor} is too old. Fix: install Python {PY_TESTED[0]}.{PY_TESTED[1]} "
                   f"(results were produced with 3.13.7).")
    elif v[:2] != PY_TESTED:
        warn.append(f"Python {v.major}.{v.minor}: results were produced with 3.13.7; numbers may differ in the "
                    f"last digits and the strict comparison may then fail.")
    # packages (analysis requirements only; figure/manuscript packages are in requirements-figures.txt)
    for line in open(os.path.join(ROOT, "requirements.txt"), encoding="utf-8"):
        m = re.match(r"\s*([A-Za-z0-9_.\-]+)==([^\s#]+)", line)
        if not m:
            continue
        name, want = m.groups()
        try:
            got = md.version(name)
        except md.PackageNotFoundError:
            err.append(f"package {name} is not installed. Fix: {INSTALL}")
            continue
        if got != want:
            warn.append(f"package {name} {got} installed, {want} tested. Fix for exact reproduction: {INSTALL}")
    # input files
    need = {"data/meta_ext.json": "external hold-out metadata (scripts/ext01_build.py)",
            "data/pvdaq_hourly": "PVDAQ hourly tables (scripts/s2_preprocess.py)",
            "data/pvdaq_ext": "external hold-out tables (scripts/ext01_build.py)",
            "data/era5": "ERA5 tables (scripts/s1b_era5.py, scripts/ext01_build.py)"}
    for rel, what in need.items():
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p) or (os.path.isdir(p) and not any(f.endswith(".csv") for f in os.listdir(p))):
            err.append(f"{rel} missing or empty: {what}. Fix: use the repository's data/ folder or run the "
                       f"data-preparation scripts listed in README.md.")
    if not any(os.path.exists(os.path.join(DATA, f)) for f in ("meta_open_units.json", "meta_pvdaq_crh.json")):
        err.append("data/meta_open_units.json missing: unit metadata. Fix: restore it from the repository.")
    # checksums of the included open inputs (repository copy)
    sums = os.path.join(DATA, "SHA256SUMS.txt")
    if os.path.exists(sums):
        bad = []
        for line in open(sums, encoding="utf-8"):
            if not line.strip():
                continue
            h, rel = line.split(None, 1); rel = rel.strip()
            p = os.path.join(ROOT, rel)
            if not os.path.exists(p):
                bad.append(f"missing {rel}")
            elif hashlib.sha256(open(p, "rb").read()).hexdigest() != h:
                bad.append(f"checksum {rel}")
        if bad:
            err.append(f"{len(bad)} input file(s) differ from data/SHA256SUMS.txt, e.g. {bad[:3]}. Fix: restore data/ "
                       f"from the repository (line-ending conversion by git or an editor also changes checksums).")
    else:
        warn.append("data/SHA256SUMS.txt not found: input checksums not verified (inputs rebuilt locally?).")
    # Task 13 (level L1)
    sys.path.insert(0, SCR)
    import prepare_task13 as T13
    t13 = T13.verify(quiet=True)
    if t13 and not NO_L1:
        err.append("IEA PVPS Task 13 files not ready (" + "; ".join(t13[:2]) + (" ..." if len(t13) > 2 else "")
                   + "). Fix: python scripts/prepare_task13.py --download (or download manually, see that script), "
                   "or run the 204 PVDAQ cases only: python run_open_analysis.py --no-l1")
    elif NO_L1:
        warn.append("--no-l1: the laboratory-to-field case (L1) is omitted; L1 rows are not compared.")
    if os.path.isdir(os.path.join(ROOT, "data_restricted")):
        err.append("data_restricted/ found: this script reproduces the open-data analysis only. Fix: run it in a "
                   "folder without restricted data.")
    print("=== preflight")
    for w in warn:
        print("  WARNING:", w)
    for e in err:
        print("  ERROR:  ", e)
    print("=== preflight:", "passed" if not err else f"{len(err)} error(s)", flush=True)
    return err


def run(args):
    t = time.time()
    print(f"\n=== {' '.join(args)}", flush=True)
    env = dict(os.environ, ECGB_SKIP_L1="1") if NO_L1 else None
    r = subprocess.run([sys.executable] + args, cwd=SCR, env=env)
    print(f"=== {args[0]}: exit {r.returncode}, {time.time() - t:.0f} s", flush=True)
    return r.returncode


if __name__ == "__main__":
    if preflight():
        sys.exit(2)
    if "--preflight" in sys.argv:
        sys.exit(0)
    steps = ([] if "--checks" in sys.argv else [[s] for s in CHAIN]) + CHECKS
    fails = [s[0] for s in steps if run(s) != 0]
    print("\nALL STEPS PASSED" + (" (without L1)" if NO_L1 else "") if not fails else f"\nFAILED: {fails}")
    sys.exit(1 if fails else 0)
