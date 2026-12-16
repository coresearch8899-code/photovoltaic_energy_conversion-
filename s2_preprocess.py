"""S2: daily PVDAQ CSVs -> hourly UTC table per system (POA, Tmod, Tamb, wind, P_dc or P_ac).

Clock offset is estimated from data: the shift (whole hours) that maximises the correlation between
hourly POA and clear-sky POA computed in UTC. Output: data/pvdaq_hourly/hourly_<sid>.csv and the unit entries of
data/meta_pvdaq_crh.json. Usage: python s2_preprocess.py 1403 1422 ... (the analysed units are listed in README).
"""
import glob, json, os, re, sys
import numpy as np, pandas as pd, pvlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.environ.get("ECGB_RAW") or os.path.join(ROOT, "data_raw")   # written by s00/s1
WORK = os.path.join(ROOT, "data", "pvdaq_hourly")
META_F = os.path.join(ROOT, "data", "meta_pvdaq_crh.json")
rd = lambda p: pd.read_parquet(glob.glob(os.path.join(RAW, p + "_part*"))[0]).set_index("system_id")
SITE, SYS, MOUNT, MODS = rd("site"), rd("system"), rd("mount"), pd.read_parquet(glob.glob(os.path.join(RAW, "modules_part*"))[0])


def pick(cols, pat, excl=None):
    c = [x for x in cols if re.search(pat, x, re.I) and not (excl and re.search(excl, x, re.I))]
    return c


def load(sid):
    fs = sorted(glob.glob(os.path.join(RAW, "pvdaq", str(sid), "*.csv")))
    df = pd.concat((pd.read_csv(f, low_memory=False) for f in fs), ignore_index=True)
    df["measured_on"] = pd.to_datetime(df["measured_on"], errors="coerce")
    df = df.dropna(subset=["measured_on"]).set_index("measured_on").sort_index()
    df = df[~df.index.duplicated()]
    cols = [c for c in df.columns if c != "system_id"]
    df = df[cols].apply(pd.to_numeric, errors="coerce")
    # unit conversion by suffix: *_f__ = Fahrenheit, *_k__ = Kelvin
    for c in cols:
        if re.search(r"temp.*_f__\d+$", c): df[c] = (df[c] - 32) / 1.8
        elif re.search(r"temp.*_k__\d+$", c): df[c] = df[c] - 273.15
    # keep only columns that carry data in >= 20 % of rows (files mix sensor families over years)
    cols = [c for c in cols if df[c].notna().mean() >= 0.2]
    poa = pick(cols, r"^poa_irradiance__\d+$") or pick(cols, r"^poa_irradiance", r"refcell") or pick(cols, r"poa")
    tm = pick(cols, r"module_temp|back_temp|bom", r"unbiased")
    ta = pick(cols, r"ambient_temp")
    ws = pick(cols, r"wind_speed")
    dcp = (pick(cols, r"^dc_power__\d+$") or pick(cols, r"^dc_power_hw__\d+$") or pick(cols, r"dc_power"))[:1]
    if not poa:
        raise ValueError(f"system {sid}: no POA column in downloaded years")
    out = pd.DataFrame(index=df.index)
    out["poa"] = df[poa[0]]
    T = df[tm].where((df[tm] >= -25) & (df[tm] <= 95)) if tm else None
    if tm:  # drop stuck sensors (std < 0.05 K over the record)
        T = T[[c for c in tm if T[c].std() > 0.05]]
    out["tmod"] = T.median(axis=1) if tm and T.shape[1] else np.nan
    out["tamb"] = df[ta[0]] if ta else np.nan
    out["ws_meas"] = df[ws[0]] if ws else np.nan
    src = None
    if dcp:
        out["p"] = df[dcp].sum(axis=1, min_count=len(dcp)); src = "dc_power"
    else:
        vs = pick(cols, r"dc_voltage")
        if vs:
            p = 0
            for v in vs:
                pre = v.split("dc_voltage")[0]
                ii = pick(cols, "^" + re.escape(pre) + r"dc_(pos_)?current")
                p = p + df[v] * df[ii].sum(axis=1, min_count=len(ii))
            out["p"] = p; src = "V*I dc"
        else:
            acp = pick(cols, r"ac_power")
            out["p"] = df[acp].sum(axis=1, min_count=len(acp)); src = "ac_power"
    # power unit check against nameplate: kW-logged series give P/(G*kWp) ~ 1e-3
    kw = float(SYS.loc[sid, "power"] or np.nan)
    d = out[(out.poa > 600) & (out.poa < 1000)]
    ratio = float((d["p"] / d["poa"]).median() / kw) if len(d) else np.nan
    unit = "W"
    if ratio < 0.05:
        out["p"] = out["p"] * 1000.0; unit = "kW->W"
    info = dict(poa=poa[0], tmod=tm, tamb=ta[:1], ws=ws[:1], power=src, power_unit=unit, pr_raw=ratio, n_raw=len(df))
    # sampling step and hourly means (require >= 50 % coverage within the hour)
    h = out.resample("1h")
    cnt = h["poa"].count()
    step = pd.Series(out.index).diff().dt.total_seconds().median()
    need = max(1, int(0.5 * 3600 / step))
    hr = h.mean()[cnt >= need]
    info["step_s"] = float(step)
    return hr, info


def clock_offset(hr, lat, lon, tilt, az):
    loc = pvlib.location.Location(lat, lon)
    best = (None, -2)
    for k in range(-12, 13):
        t = (hr.index + pd.Timedelta(hours=k) + pd.Timedelta(minutes=30)).tz_localize("UTC")
        sp = loc.get_solarposition(t)
        cs = loc.get_clearsky(t, model="haurwitz")
        dni = pvlib.irradiance.disc(cs["ghi"], sp["zenith"], t)["dni"]
        poa = pvlib.irradiance.get_total_irradiance(tilt, az, sp["apparent_zenith"], sp["azimuth"], dni, cs["ghi"],
                                                    (cs["ghi"] - dni * np.cos(np.radians(sp["zenith"]))).clip(0))["poa_global"]
        r = np.corrcoef(hr["poa"].fillna(0).values, poa.fillna(0).values)[0, 1]
        if r > best[1]: best = (k, r)
    return best


if __name__ == "__main__":
    sids = [int(x) for x in sys.argv[1:]] or [int(os.path.basename(p)) for p in glob.glob(os.path.join(RAW, "pvdaq", "*")) if os.path.isdir(p)]
    os.makedirs(WORK, exist_ok=True)
    mf = META_F
    meta = json.load(open(mf)) if os.path.exists(mf) else {}
    for sid in sids:
        hr, info = load(sid)
        lat, lon = float(SITE.loc[sid, "latitude"]), float(SITE.loc[sid, "longitude"])
        tilt = float(MOUNT.loc[sid, "tilt"] or 0) if str(MOUNT.loc[sid, "tilt"]) not in ("", "None", "nan") else 20.0
        az = float(MOUNT.loc[sid, "azimuth"]) if str(MOUNT.loc[sid, "azimuth"]) not in ("", "None", "nan") else 180.0
        k, r = clock_offset(hr, lat, lon, tilt, az)
        hr.index = hr.index + pd.Timedelta(hours=k)  # -> UTC, hour-beginning
        hr.index.name = "utc"
        hr.to_csv(os.path.join(WORK, f"hourly_{sid}.csv"))
        mods = MODS[MODS.system_id == sid]
        info.update(sid=sid, lat=lat, lon=lon, tilt=tilt, azimuth=az, elev=float(SITE.loc[sid, "elevation"] or 0),
                    climate=str(SITE.loc[sid, "climate_type"]), kw=float(SYS.loc[sid, "power"] or np.nan),
                    module_type="|".join(sorted(set(mods["type"].astype(str)))), module_model="|".join(sorted(set(mods["model"].astype(str)))),
                    utc_shift_h=k, clock_r=round(float(r), 4), n_hours=int(len(hr)))
        meta[str(sid)] = info
        print(sid, {x: info[x] for x in ("power", "utc_shift_h", "clock_r", "n_hours", "kw", "climate")}, flush=True)
        json.dump(meta, open(mf, "w"), indent=1, default=str)
