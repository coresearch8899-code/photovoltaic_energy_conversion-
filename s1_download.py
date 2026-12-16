"""S1: download PVDAQ daily CSVs for the pilot systems (two best-covered consecutive years each)."""
import requests, re, os, sys, json, collections
from concurrent.futures import ThreadPoolExecutor
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.environ.get("ECGB_RAW") or os.path.join(ROOT, "data_raw")  # written by s00/s1
B="https://oedi-data-lake.s3.amazonaws.com/"; OUT=os.path.join(RAW, "pvdaq")
SIDS=[1403,1422,1423,1429,4,10,50,51,1284,1289,34,1276,1278,1201,1202,1204,1239,1367]
s=requests.Session(); s.headers["User-Agent"]="research-client"
a=requests.adapters.HTTPAdapter(pool_maxsize=24,max_retries=3); s.mount("https://",a)
def keys(p):
    out=[];mk=""
    while True:
        r=s.get(B+f"?prefix={p}&marker={mk}",timeout=90).text
        ks=re.findall(r"<Key>([^<]+)</Key>",r); out+=ks
        if "<IsTruncated>true" not in r or not ks: break
        mk=ks[-1]
    return [k for k in out if k.endswith(".csv")]
log={}
for sid in SIDS:
    ks=keys(f"pvdaq/csv/pvdata/system_id={sid}/")
    by=collections.Counter(int(re.search(r"year=(\d+)",k).group(1)) for k in ks)
    best=max(((y,by[y]+by.get(y+1,0)) for y in by if 1990<y<2025),key=lambda t:t[1])[0]
    sel=[k for k in ks if int(re.search(r"year=(\d+)",k).group(1)) in (best,best+1)]
    os.makedirs(os.path.join(OUT, str(sid)),exist_ok=True)
    def get(k):
        fn=os.path.join(OUT, str(sid), k.split("/")[-1])
        if os.path.exists(fn): return 0
        b=s.get(B+k,timeout=120).content; open(fn,"wb").write(b); return len(b)
    with ThreadPoolExecutor(16) as ex: n=sum(ex.map(get,sel))
    log[sid]={"years":[best,best+1],"files":len(sel),"bytes":n}
    print(sid,log[sid],flush=True)
    json.dump(log,open(os.path.join(OUT, "download_log.json"),"w"),indent=1)
print("DONE",flush=True)
