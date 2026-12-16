"""Retry external units whose best-covered years had no POA column: pick the best consecutive years among those
whose first daily file contains a poa_irradiance column, then build as in ext01_build."""
import collections, json, os, re, shutil, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import ext01_build as X

meta = json.load(open(X.MF))
for sid in [int(s) for s, m in meta.items() if "error" in m and "no POA" in m["error"]]:
    ks = X.keys(f"pvdaq/csv/pvdata/system_id={sid}/")
    years = collections.defaultdict(list)
    for k in ks: years[int(re.search(r"year=(\d+)", k).group(1))].append(k)
    good = []
    for y in sorted(years):
        if not (1990 < y < 2024): continue
        head = X.s.get(X.B + sorted(years[y])[len(years[y]) // 2], timeout=60).text.split("\n", 1)[0]
        if "poa" in head.lower(): good.append(y)
    cand = [(y, len(years[y]) + (len(years[y + 1]) if y + 1 in good else 0)) for y in good]
    if not cand:
        meta[str(sid)] = {"error": "no POA column in any year"}; print(sid, "no POA in any year", flush=True); continue
    best = max(cand, key=lambda t: t[1])[0]
    d = os.path.join(X.RAW, "pvdaq", str(sid)); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    sel = [k for k in ks if int(re.search(r"year=(\d+)", k).group(1)) in (best, best + 1)]
    for k in sel:
        open(os.path.join(d, k.split("/")[-1]), "wb").write(X.s.get(X.B + k, timeout=120).content)
    del meta[str(sid)]
    json.dump(meta, open(X.MF, "w"), indent=1, default=str)
    X.EXT = [sid]
    X.download = lambda s_, _y=[best, best + 1], _n=len(sel): (_y, _n, 0)  # files already in place
    try:
        X_main = open(X.__file__, encoding="utf-8").read().split('if __name__ == "__main__":')[1]
        import textwrap; exec(textwrap.dedent(X_main), X.__dict__)
    except Exception as e:
        print(sid, "FAILED", repr(e)[:200], flush=True)
    meta = json.load(open(X.MF))
print("RETRY DONE", flush=True)
