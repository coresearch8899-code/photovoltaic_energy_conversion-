"""S5: Chiang Rai hospital (CRH) rooftop zones as tropical TARGET systems, same format as the PVDAQ hourly files.

This is the code that built the restricted case-study inputs (released as s5_crh_build.py). It needs the restricted
hospital data, which are not public; site-specific values (input paths, portal zone labels, capacities, position) are
read from data_restricted/crh/crh_config.json, which is kept with the restricted data and is not distributed.

Weather: rooftop station 5-min series (plane-of-array sensor, tilt 11.5 deg), in UTC. Power: portal zone AC power,
30-min, local time stamps. The lag between power stamps and UTC is estimated from the data (maximum correlation with
the station POA irradiance over 30-min steps), not assumed. Output: data_restricted/crh/hourly_<sid>.csv (hourly
means of complete hours) and the zone entries of data/meta_pvdaq_crh.json. Outputs are never exported.

crh_config.json keys: station_pkl, zone_csv, zone_csv_usecols [zone, time, power kW], lat, lon, elev, tilt, azimuth,
zones {sid: [portal label, kWp]}.
"""
import json, os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRH_DIR = os.path.join(ROOT, "data_restricted", "crh")
CFG = json.load(open(os.path.join(CRH_DIR, "crh_config.json"), encoding="utf-8-sig"))
META_F = os.path.join(ROOT, "data", "meta_pvdaq_crh.json")

st = pd.read_pickle(CFG["station_pkl"])[["G_poa", "Tm", "Ta", "v", "G_ghi"]]
st30 = st.resample("30min").mean()
z = pd.read_csv(CFG["zone_csv"], usecols=CFG["zone_csv_usecols"], encoding="utf-8")
z.columns = ["zone", "t", "p_kw"]
z["t"] = pd.to_datetime(z["t"])
meta = json.load(open(META_F)) if os.path.exists(META_F) else {}
for sid_s, (label, kwp) in CFG["zones"].items():
    sid = int(sid_s)
    s = z[z.zone == label].drop_duplicates("t").set_index("t")["p_kw"].astype(float)
    best = None
    for lag in range(-24, 25):  # 30-min steps: UTC = local - 7 h + lag*30 min
        x = s.copy(); x.index = x.index - pd.Timedelta(hours=7) + pd.Timedelta(minutes=30 * lag)
        j = pd.concat([x, st30["G_poa"]], axis=1, join="inner").dropna()
        j = j[j.G_poa > 20]
        r = j.corr().iloc[0, 1]
        if best is None or r > best[1]: best = (lag, r)
    lag = best[0]
    s.index = s.index - pd.Timedelta(hours=7) + pd.Timedelta(minutes=30 * lag)
    df = pd.concat([s.rename("p_kw"), st30], axis=1, join="inner")
    hr = df.resample("1h").mean()
    cnt = df["p_kw"].resample("1h").count()
    hr = hr[cnt == 2]
    out = pd.DataFrame({"poa": hr.G_poa, "tmod": hr.Tm, "tamb": hr.Ta, "ws_meas": hr.v, "p": hr.p_kw * 1000.0}, index=hr.index)
    out.index.name = "utc"
    out.to_csv(os.path.join(CRH_DIR, f"hourly_{sid}.csv"))
    meta[str(sid)] = dict(sid=sid, lat=CFG["lat"], lon=CFG["lon"], tilt=CFG["tilt"], azimuth=CFG["azimuth"],
                          elev=CFG["elev"], climate="Cwa", kw=kwp, module_type="mono-Si",
                          module_model="CRH (module model undocumented)", power="ac_power (portal, zone)",
                          utc_shift_h=f"-7 h + {lag}x30 min (data-estimated)", clock_r=round(float(best[1]), 4),
                          n_hours=int(len(out)),
                          note="weather from one rooftop station; array orientations of the zone differ from the sensor plane")
    print(sid, "lag(30min steps)", lag, "r", round(best[1], 3), "hours", len(out), out.index.min(), out.index.max(), flush=True)
json.dump(meta, open(META_F, "w"), indent=1, default=str)

# ERA5 at the site (open data; same request and format as s1b_era5.py) for the monitoring period -> data/era5/<sid>.csv
import requests
V = ("temperature_2m,relative_humidity_2m,dew_point_2m,wind_speed_10m,cloud_cover,shortwave_radiation,"
     "direct_normal_irradiance,diffuse_radiation,surface_pressure")
u = ("https://archive-api.open-meteo.com/v1/archive?latitude=%.4f&longitude=%.4f&start_date=%s&end_date=%s"
     "&hourly=%s&models=era5&timezone=GMT&wind_speed_unit=ms") % (CFG["lat"], CFG["lon"], CFG["era5_start"], CFG["era5_end"], V)
era = pd.DataFrame(requests.get(u, timeout=120).json()["hourly"])
os.makedirs(os.path.join(ROOT, "data", "era5"), exist_ok=True)
for sid_s in CFG["zones"]:
    era.to_csv(os.path.join(ROOT, "data", "era5", f"{sid_s}.csv"), index=False)
print("ERA5", era.shape, flush=True)

