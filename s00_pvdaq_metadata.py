"""S00: download the PVDAQ metadata tables (system, site, metrics, mount, modules, other instruments) from the OEDI
data lake and merge the per-system metric tables into all_metrics.csv. Used by s0_inventory.py, s1b_era5.py and
s2_preprocess.py. Output folder: data_raw/ (or $ECGB_RAW).
"""
import glob, os, re
import pandas as pd, requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.environ.get("ECGB_RAW") or os.path.join(ROOT, "data_raw")
os.makedirs(RAW, exist_ok=True)
B = "https://oedi-data-lake.s3.amazonaws.com/"
s = requests.Session(); s.headers["User-Agent"] = "research-client"
for p in ["system", "site", "metrics", "mount", "modules", "other-instruments"]:
    r = s.get(B + f"?prefix=pvdaq/parquet/{p}/", timeout=60).text
    ks = re.findall(r"<Key>([^<]+)</Key>", r)
    print(p, len(ks), "objects", flush=True)
    for k in ks:
        if k.endswith(".parquet") or k.endswith(".csv"):
            open(os.path.join(RAW, p + "_" + k.split("/")[-1]), "wb").write(s.get(B + k, timeout=120).content)
ms = []
for f in glob.glob(os.path.join(RAW, "metrics_*")):
    m = pd.read_parquet(f); m["sid"] = int(re.search(r"system_(\d+)", f).group(1)); ms.append(m)
pd.concat(ms).to_csv(os.path.join(RAW, "all_metrics.csv"), index=False)
print("metadata written to", RAW)
