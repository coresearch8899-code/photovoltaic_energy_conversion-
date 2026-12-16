"""External hold-out set: PVDAQ fixed-tilt systems NOT used anywhere in the main analysis.

Steps per system: download the two best-covered consecutive years (<= 2024) from the OEDI PVDAQ lake,
build hourly UTC tables with the same rules as s2_preprocess (clock offset from clear-sky correlation),
and fetch ERA5 (Open-Meteo archive) for the same years.
Outputs: data/pvdaq_ext/hourly_<sid>.csv, data/era5/<sid>.csv, data/meta_ext.json
Target-only use: module temperature is NOT required.
"""
import collections, glob, json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests

sys.path.insert(0, os.path.dirname(__file__))
import s2_preprocess as S2   # reuse load() and clock_offset(); metadata tables come from the PECTB inventory

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data_raw_ext")
OUT = os.path.join(ROOT, "data", "pvdaq_ext")
ERA = os.path.join(ROOT, "data", "era5")
MF = os.path.join(ROOT, "data", "meta_ext.json")
for d in (RAW, OUT, ERA): os.makedirs(d, exist_ok=True)
EXT = [2, 3, 33, 35, 36, 1200, 1201, 1202, 1229, 1230, 1231, 1277, 1283, 1418, 1419, 1420, 1432, 1433]
B = "https://oedi-data-lake.s3.amazonaws.com/"
s = requests.Session(); s.headers["User-Agent"] = "research-client"
s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=24, max_retries=3))


def keys(p):
    out, mk = [], ""
    while True:
        r = s.get(B + f"?prefix={p}&marker={mk}", timeout=90).text
        ks = re.findall(r"<Key>([^<]+)</Key>", r); out += ks
        if "<IsTruncated>true" not in r or not ks: break
        mk = ks[-1]
    return [k for k in out if k.endswith(".csv")]


def download(sid):
    ks = keys(f"pvdaq/csv/pvdata/system_id={sid}/")
    by = collections.Counter(int(re.search(r"year=(\d+)", k).group(1)) for k in ks)
    best = max(((y, by[y] + by.get(y + 1, 0)) for y in by if 1990 < y < 2024), key=lambda t: t[1])[0]
    sel = [k for k in ks if int(re.search(r"year=(\d+)", k).group(1)) in (best, best + 1)]
    d = os.path.join(RAW, "pvdaq", str(sid)); os.makedirs(d, exist_ok=True)

    def get(k):
        fn = os.path.join(d, k.split("/")[-1])
        if os.path.exists(fn): return 0
        b = s.get(B + k, timeout=120).content; open(fn, "wb").write(b); return len(b)
    with ThreadPoolExecutor(16) as ex: n = sum(ex.map(get, sel))
    return [best, best + 1], len(sel), n


def era5(sid, lat, lon, y0, y1):
    fn = os.path.join(ERA, f"{sid}.csv")
    if os.path.exists(fn): return
    V = "temperature_2m,wind_speed_10m"
    u = ("https://archive-api.open-meteo.com/v1/archive?latitude=%.4f&longitude=%.4f&start_date=%d-01-01&end_date=%d-12-31"
         "&hourly=%s&models=era5&timezone=GMT&wind_speed_unit=ms") % (lat, lon, y0, y1, V)
    for _ in range(8):
        try:
            j = requests.get(u, timeout=120).json()
            if "hourly" in j: break
        except Exception: pass
        time.sleep(65)
    pd.DataFrame(j["hourly"]).to_csv(fn, index=False)


if __name__ == "__main__":
    meta = json.load(open(MF)) if os.path.exists(MF) else {}
    S2.RAW = RAW  # S2.load reads RAW\pvdaq\<sid>\*.csv
    for sid in EXT:
        if str(sid) in meta: continue
        try:
            yrs, nf, nb = download(sid)
            hr, info = S2.load(sid)
            lat, lon = float(S2.SITE.loc[sid, "latitude"]), float(S2.SITE.loc[sid, "longitude"])
            tl = S2.MOUNT.loc[sid, "tilt"]; az = S2.MOUNT.loc[sid, "azimuth"]
            tilt = float(tl) if str(tl) not in ("", "None", "nan") else 20.0
            az = float(az) if str(az) not in ("", "None", "nan") else 180.0
            k, r = S2.clock_offset(hr, lat, lon, tilt, az)
            hr.index = hr.index + pd.Timedelta(hours=k); hr.index.name = "utc"
            hr.to_csv(os.path.join(OUT, f"hourly_{sid}.csv"))
            era5(sid, lat, lon, yrs[0], min(yrs[1], 2024))
            mods = S2.MODS[S2.MODS.system_id == sid]
            info.update(sid=sid, years=yrs, files=nf, lat=lat, lon=lon, tilt=tilt, azimuth=az,
                        climate=str(S2.SITE.loc[sid, "climate_type"]), kw=float(S2.SYS.loc[sid, "power"] or np.nan),
                        module_type="|".join(sorted(set(mods["type"].astype(str)))), utc_shift_h=k, clock_r=round(float(r), 4),
                        n_hours=int(len(hr)), name=str(S2.SYS.loc[sid, "public_name"]))
            meta[str(sid)] = info
            print(sid, {x: info[x] for x in ("years", "power", "power_unit", "utc_shift_h", "clock_r", "n_hours", "kw", "climate")}, flush=True)
        except Exception as e:
            meta[str(sid)] = {"error": repr(e)[:300]}
            print(sid, "FAILED", repr(e)[:200], flush=True)
        json.dump(meta, open(MF, "w"), indent=1, default=str)
    print("DONE", flush=True)
