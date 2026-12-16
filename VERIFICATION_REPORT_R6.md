# ECGB verification report (R6)

Generated 2026-12-11 by scripts/make_verification_report.py. Full run: study folder with all data; open-only run: separate folder without `data_restricted/`.

| Item | Criterion | Result | Passed |
|---|---|---|---|
| Open transfer count | 205 open cases (229 in total) | 205 open + 24 restricted = 229 | yes |
| Restricted data access | no restricted folder or unit in the open-only run | data_restricted present: False; restricted units in open-run case table: none | yes |
| Prior contamination | check_leakage.py passes in both runs | full 9/9, open-only 8/8 checks passed | yes |
| Point-estimate agreement | |diff| <= 1e-9 + 1e-7|x| on every open-level row | 381/381 columns, 2200/2200 rows; max |diff| 0.0e+00 | yes |
| Bootstrap agreement | same seed and protocol: interval limits identical (per-analysis random streams, R6) | 70/70 interval columns identical; max |diff| 0.0e+00 | yes |
| Case IDs | identical stable case keys (level:source>target) of all open cases in both runs | 205 of 205 open keys matched; only in full run 0, only in open run 0 (integer case numbers are run-local and not compared) | yes |
| Bootstrap weight rule | M_s if source site = target site, else M_s*M_t (explicit loop vs engine) | 207/207 designs identical (incl. 3265 same-site cases) | yes |
| Output files | SHA-256 of every compared table; open-level content hashed in both runs | 24/24 tables with identical open-level content hash | yes |

Why the R4/R5 intervals differed by up to 7 % of their width: all bootstraps drew from one shared random stream, so skipping the restricted levels in the open-only run shifted every later draw. Since R6 every bootstrap uses its own stream, seeded by the base seed and a hash of the analysis tag (`ecgb_engine.stream`), and the open-only run reproduces every interval limit exactly. Point estimates were identical in R4/R5 and remain so; the R6 full-run intervals differ from R5 only by Monte Carlo variation (tables/r6_R5_vs_R6_full.csv).

Table checksums: tables/r6_verification_checksums.csv.
