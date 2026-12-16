"""S0: inventory PVDAQ systems that carry the variables needed for a thermal-electrical transfer test."""
import pandas as pd, glob
pd.set_option("display.width",320); pd.set_option("display.max_columns",40); pd.set_option("display.max_rows",400); pd.set_option("display.max_colwidth",28)
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.environ.get("ECGB_RAW") or os.path.join(ROOT, "data_raw")  # written by s00/s1
R = os.path.join(ROOT, "work"); os.makedirs(R, exist_ok=True)
rd=lambda p: pd.read_parquet(glob.glob(os.path.join(RAW, p+"_part*"))[0])
sy,si,mo,mt=rd("system"),rd("site"),rd("modules"),rd("mount")
M=pd.read_csv(os.path.join(RAW, "all_metrics.csv"))
n=M.sensor_name.str.lower()+" "+M.common_name.str.lower()
flags={"poa":n.str.contains("poa"),"tmod":n.str.contains("module_temp|back|module temp|bom"),"tamb":n.str.contains("ambient"),
       "wind":n.str.contains("wind_speed|wind speed"),"dc":n.str.contains("dc_power"),"ac":n.str.contains("ac_power")}
F=pd.DataFrame({k:v.groupby(M.sid).any() for k,v in ((k,v.values) for k,v in flags.items())}) if False else pd.concat({k:pd.Series(v.values,index=M.sid).groupby(level=0).any() for k,v in flags.items()},axis=1)
F["n_tmod"]=pd.Series(flags["tmod"].values,index=M.sid).groupby(level=0).sum()
T=F.join(sy.set_index("system_id")[["public_name","power","started_on","ended_on"]]).join(si.set_index("system_id")[["location","climate_type","latitude","elevation"]]).join(mt.set_index("system_id")[["tilt","azimuth","tracking","type"]].rename(columns={"type":"mount"}))
mtype=mo.groupby("system_id").agg(mod_type=("type",lambda s:"|".join(sorted(set(map(str,s))))),mod_model=("model",lambda s:"|".join(sorted(set(map(str,s))))[:28]))
T=T.join(mtype)
T.to_csv(os.path.join(R, "s0_inventory_all.csv"))
C=T[T.poa&T.tmod&T.tamb&(T.dc|T.ac)]
print(len(T),"systems;",len(C),"with POA+Tmod+Tamb+power; with wind:",int(C.wind.sum()))
print(C.drop(columns=["poa","tmod","tamb"]).sort_values("location"))
C.to_csv(os.path.join(R, "s0_candidates.csv"))
