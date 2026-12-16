"""R6 check of the two-way site-cluster bootstrap weights (Tables S24, S26 and every site interval).

The rule is implemented a second time as an explicit loop, exactly as stated in the Methods:
    if source_site == target_site: weight = multiplicity[source_site]
    else:                          weight = multiplicity[source_site] * multiplicity[target_site]
and compared, resample by resample, with ecgb_engine.unit_bootstrap_weights on (a) the real case tables of every
design that is bootstrapped and (b) random synthetic designs. Both use the same random stream, so the weights must be
identical. Writes tables(_open)/r6_bootstrap_weight_check.csv; exit 1 on any difference.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ecgb_core as C
import ecgb_engine as EN


def explicit(src, tgt, rng, n_boot):
    sites = np.unique(np.concatenate([src, tgt]))
    for _ in range(n_boot):
        draws = rng.multinomial(len(sites), np.ones(len(sites)) / len(sites))
        mult = {s: float(m) for s, m in zip(sites, draws)}
        w = []
        for s, t in zip(src, tgt):
            if s == t:
                w.append(mult[s])
            else:
                w.append(mult[s] * mult[t])
        yield np.array(w)


res = []
ck = pd.read_csv(os.path.join(C.WORK, "r2_case_k_core.csv"))
ek = pd.read_csv(os.path.join(C.WORK, "r2_case_k_external.csv"))
designs = {f"core {L}": ck[(ck.level == L) & (ck.k == 14)] for L in ck.level.unique() if L != "L1"}
designs.update({f"external {L}": ek[(ek.level == L) & (ek.k == 14)] for L in ek.level.unique()})
rng0 = np.random.default_rng(1)
for i in range(200):  # synthetic designs with many same-site and cross-site cases
    n_sites = rng0.integers(2, 9); n = rng0.integers(3, 60)
    s = rng0.integers(0, n_sites, n); t = np.where(rng0.random(n) < 0.4, s, rng0.integers(0, n_sites, n))
    designs[f"synthetic {i}"] = pd.DataFrame(dict(src_site=s.astype(str), tgt_site=t.astype(str)))
for name, c in designs.items():
    a = list(EN.unit_bootstrap_weights(c.src_site.values, c.tgt_site.values, EN.stream(99, name), 500))
    b = list(explicit(c.src_site.values, c.tgt_site.values, EN.stream(99, name), 500))
    d = max(float(np.max(np.abs(x - y))) for x, y in zip(a, b))
    same = int((c.src_site.values == c.tgt_site.values).sum())
    res.append(dict(design=name, cases=len(c), same_site_cases=same, resamples=500, max_abs_diff=d, passed=d == 0.0))
R = pd.DataFrame(res)
R.to_csv(os.path.join(C.TAB, "r6_bootstrap_weight_check.csv"), index=False)
real = R[~R.design.str.startswith("synthetic")]
print(real.to_string(index=False))
print(f"synthetic designs: {int(R.design.str.startswith('synthetic').sum())}, all identical: {bool(R[R.design.str.startswith('synthetic')].passed.all())}")
sys.exit(0 if R.passed.all() else 1)
