"""S1b: ERA5 hourly met (Open-Meteo archive API, UTC) at each pilot site for the downloaded years -> data/era5/<sid>.csv."""
import requests, json, glob, pandas as pd, os, time
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.environ.get("ECGB_RAW") or os.path.join(ROOT, "data_raw")  # written by s00/s1
ERA = os.path.join(ROOT, "data", "era5")
si=pd.read_parquet(glob.glob(os.path.join(RAW, "site_part*"))[0]).set_index("system_id")
log=json.load(open(os.path.join(RAW, "pvdaq", "download_log.json")))
os.makedirs(ERA,exist_ok=True)
V="temperature_2m,relative_humidity_2m,dew_point_2m,wind_speed_10m,cloud_cover,shortwave_radiation,direct_normal_irradiance,diffuse_radiation,surface_pressure"
for sid,v in log.items():
    fn=os.path.join(ERA, f"{sid}.csv")
    if os.path.exists(fn): continue
    lat,lon=float(si.loc[int(sid),"latitude"]),float(si.loc[int(sid),"longitude"])
    y0,y1=v["years"]
    u=("https://archive-api.open-meteo.com/v1/archive?latitude=%.4f&longitude=%.4f&start_date=%d-01-01&end_date=%d-12-31"
       "&hourly=%s&models=era5&timezone=GMT&wind_speed_unit=ms")%(lat,lon,y0,min(y1,2024),V)
    for attempt in range(6):
        j=requests.get(u,timeout=120).json()
        if "hourly" in j: break
        print(sid,"retry",str(j.get("reason",""))[:120],flush=True); time.sleep(65)
    df=pd.DataFrame(j["hourly"]); df.to_csv(fn,index=False); print(sid,lat,lon,df.shape,flush=True); time.sleep(2)
