# ECGB: recalibrating transferred PV conversion models (release v1.0-ECM-submission)

Code, case manifest and aggregate results for "Recalibrating transferred photovoltaic energy conversion models with
limited field data" (prepared for submission to Energy Conversion and Management).

## Contents
* `run_open_analysis.py` checks the environment and inputs (preflight), runs the whole open-data analysis and the
  checks (exit code 0 only if all pass).
* `requirements.txt` analysis and data preparation; `requirements-figures.txt` figures and manuscript build;
  `requirements-lock.txt` and `requirements-figures-lock.txt` the exact environments of the clean-venv test.
* `scripts/` analysis code. `ecgb_core.py` (models, QC, fitting) and `ecgb_engine.py` (window evaluation, shrinkage,
  bootstrap, per-analysis random streams) are libraries.
* `results/` every aggregate table reported in the manuscript and supplementary material (r2_* to r6_*).
* `ecgb_case_manifest.csv` all 229 transfer cases (205 open, 24 restricted) with a stable key `level:source>target`,
  level, source, target, physical site, L2 direction, access status, flag and valid days. Identifiers only.
* `data_manifest.csv` data sources, access and licences. `data/` open processed input data (see `data/README.md`).
* `VERIFICATION_REPORT_R6.md` result of the open-only reproduction test.

## Data
Included (open, processed, see `data/README.md`): 16 PVDAQ unit tables, 15 external hold-out tables, 33 ERA5
tables and the unit metadata, with SHA-256 checksums. With these files the analysis runs without re-downloading;
the data-preparation scripts below rebuild them from the original sources.
To be downloaded by the user: IEA PVPS Task 13 module validation data (no redistribution licence stated) into
`data/iea_t13/` with `scripts/prepare_task13.py` (see Reproduce).
Restricted: the two Chiang Rai rooftop arrays belong to the hospital and are not included. The script that
built their inputs, `scripts/s5_crh_build.py`, is included for transparency; it needs the restricted data and a site
configuration file kept with them, so it cannot be run without the hospital's permission. Their rows in the result
tables (levels L2r and L5) are aggregates. No restricted case enters prior estimation, decision-boundary fitting or
risk-model calibration within the core open-data analysis; restricted data are used only for the case-study
evaluations (L2r, L5) and explicitly identified sensitivity analyses.

## Reproduce
    python -m pip install -r requirements.txt     # Python 3.13.7
    # Quick route: data/ already holds the processed open inputs
    #   python scripts/prepare_task13.py --download
    #   python run_open_analysis.py          (or --no-l1 without Task 13)
    # Full route (rebuild the inputs from the original sources):
    cd scripts
    python s00_pvdaq_metadata.py     # PVDAQ metadata tables -> data_raw/
    python s0_inventory.py           # inventory of systems with POA, module and ambient temperature, power -> work/
    python s1_download.py            # PVDAQ raw CSVs of the pilot systems (two best-covered years) -> data_raw/pvdaq/
    python s1b_era5.py               # ERA5 via Open-Meteo -> data/era5/
    python s2_preprocess.py 10 1204 1239 1276 1278 1284 1289 1367 1403 1422 1423 1429 34 4 50 51
                                     # hourly UTC tables -> data/pvdaq_hourly/, metadata -> data/meta_pvdaq_crh.json
    python ext01_build.py            # external hold-out set -> data/pvdaq_ext/, data/era5/, data/meta_ext.json
    python prepare_task13.py --download   # Task 13 files -> data/iea_t13/, SHA-256 verified
    cd ..
    python run_open_analysis.py      # preflight -> p02 -> p06 -> p09 -> p11 -> checks (~10-20 min)
    python run_open_analysis.py --no-l1   # if Task 13 is unavailable: 204 PVDAQ cases, L1 rows not compared

IEA PVPS Task 13 (level L1): the files are not redistributed (no redistribution licence stated by PVPMC/SUPSI).
Dataset page: https://pvpmc.sandia.gov/datasets/iea-pvps-task-13-module-validation-dataset/. Each file is served
as https://pvpmc.sandia.gov/download/<ID>/ without an original file name and is stored under a fixed name; nothing
needs unzipping. Monthly files: `2018_07__2018_07` ... `2019_06__2019_06` (IDs 3976, 3978, 3980, 3983, 4014, 4018,
4022, 4025, 4029, 4033, 4037, 4039; semicolon-separated text); module characterization:
`characterization__characterization` (ID 3973, an Excel .xlsx workbook without extension, read with openpyxl);
report: `report__report` (ID 3773, PDF, not used). `scripts/prepare_task13.py` lists the expected SHA-256 of each
file and verifies them (`python scripts/prepare_task13.py`), and `run_open_analysis.py` repeats the check.

`ECGB_RAW` may point `data_raw/` elsewhere. The preflight of `run_open_analysis.py` checks the Python
version, the package versions against `requirements.txt`, the input files, `data/SHA256SUMS.txt` (when present) and
the Task 13 checksums, and prints a fix for each problem. Figures: `scripts/p10_figures_r2.py` and `export_figures_R8.py`;
`s5_crh_build.py` only with the restricted data. The data-preparation scripts were run once on 2026-12-10/11; their
outputs used here were checked to be byte-identical when re-run from the same raw files (2026-12-11).

Without `data_restricted/crh/`, `ecgb_core` runs in open-only mode and writes to `work_open/`, `tables_open/`,
`figures_open/`. The checks are `check_leakage.py` (re-derives every prior; 8 checks open-only, 9 with all data),
`check_bootstrap_weights.py` (explicit two-way site-cluster weight rule against the engine) and
`check_open_reproduction.py --strict-intervals` (compares `tables_open/` with `results/`).

Random seeds: site bootstrap 20261212 (p09_r2.py), paired tail bootstrap 20261213 (p11_paired_tail.py), QC
sensitivity 7 (p06_thermal_qc.py); 2000 resamples. Every bootstrapped quantity draws from its own stream
`ecgb_engine.stream(seed, *label)`, so omitting the restricted levels leaves the open resamples unchanged. Test before
submission (2026-12-11, empty folder, open data only): 205/205 open cases matched by key, 381/381 point-estimate
columns and 70/70 interval columns identical to `results/` (`VERIFICATION_REPORT_R6.md`); repeated on 2026-12-16
in a clean virtual environment from `requirements.txt` (with and without `--no-l1`).

## Design notes for checking
* Priors: leave-source-and-target-out within level, open cases only; L2r from all open L2, L5 from all open L4.
* Window statistics are case-balanced: each case has total weight one.
* Bootstrap weights: a case counts M_s if source and target lie on the same physical site, otherwise M_s x M_t
  (`ecgb_engine.unit_bootstrap_weights`; sites = units within 2 km, `results/r2_sites.csv`).
* Risk variants: plain (Eq. 9), cc_post (posterior-consistent, Eq. 10), cc (likelihood approximation).

## Citation and licence
See `CITATION.cff` and `LICENSE`.
