"""Core of the study: data loading, the thermal-electrical conversion model, daily energy tables and
recalibration strategies.

Model (fitted on a SOURCE, applied unchanged to a TARGET = zero-shot):
    thermal    T_m = T_a + G / (u0 + u1 v)                                (Faiman 2008)
    electrical p   = k (G/1000) [1 + gamma (T_m - 25)] [1 + a ln(G/1000)] (PVWatts-type with low-irradiance term)
    p is DC power per unit nameplate (AC for the portal-metered CRH zones and PVDAQ 1239).
Wind v is ERA5 10 m wind for every site (one consistent source); T_a is the site sensor unless it is
missing or departs > 10 K from ERA5.

Recalibration (one multiplicative scale factor c, estimated from k consecutive target days):
    never      c = 1
    always     c = c_hat = E_window / P_window
    threshold  c = c_hat if |ln c_hat - m| > 2 sigma_k else 1
    shrink     ln c = m + w (ln c_hat - m),  w = tau^2 / (tau^2 + sigma_k^2)
m, tau^2 : prior mean / variance of the true log scale for the transfer class (estimated without the target)
sigma_k^2: variance of ln(window ratio / annual ratio) for k-day windows, estimated from the SOURCE's own
           in-sample daily series (pre-deployment knowable); pooled across sources when the source has no
           field data (laboratory source).
"""
import glob, json, os
import numpy as np, pandas as pd, pvlib
from scipy.optimize import least_squares

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, RESTR = os.path.join(ROOT, "data"), os.path.join(ROOT, "data_restricted")
# Open-only mode: no restricted (Chiang Rai) data are read or needed. It is switched on by ECGB_OPEN_ONLY=1, and
# automatically when the restricted folder is absent (e.g. in the public package). Outputs then go to work_open/,
# tables_open/ and figures_open/, so an open-only run never overwrites the results of the full run.
OPEN_ONLY = os.environ.get("ECGB_OPEN_ONLY", "") == "1" or not os.path.isdir(os.path.join(RESTR, "crh"))
_sfx = "_open" if OPEN_ONLY else ""
WORK, FIG, TAB = (os.path.join(ROOT, d + _sfx) for d in ("work", "figures", "tables"))
for _d in (WORK, FIG, TAB):
    os.makedirs(_d, exist_ok=True)
_mf = os.path.join(DATA, "meta_pvdaq_crh.json")
META = json.load(open(_mf if os.path.exists(_mf) else os.path.join(DATA, "meta_open_units.json")))

# unit groups -----------------------------------------------------------------------------
PVDAQ_MAIN = [1403, 1422, 1423, 1429, 4, 10, 50, 1289, 1278, 1239]  # nameplate consistent with metered channel
PVDAQ_L2ONLY = []  # 34, 1276, 1204 dropped: metered channel = part of the system (P/G/kWp 0.08-6.9) and fits at bounds
RTC = [1403, 1422, 1423, 1429]  # identical hardware (opt270-60, 35 deg) in four climates
CRH = [] if OPEN_ONLY else [9002, 9003]  # Chiang Rai hospital rooftop zones 2 and 3 (restricted data)
if OPEN_ONLY:
    META = {k: v for k, v in META.items() if int(k) < 9000}
    print("ECGB: open-only mode (no restricted data); outputs in", WORK, flush=True)
FLAGGED = {1278: "gamma fitted at bound 0, k 0.60", 1239: "u0 fitted at bound 80; AC-metered"}
DAY_MIN_HOURS = 3


META_EXT = json.load(open(os.path.join(DATA, "meta_ext.json"))) if os.path.exists(os.path.join(DATA, "meta_ext.json")) else {}
# QC modes (revision): "base" = main analysis; "minimal" = sensor-range checks only (no performance-ratio filter,
# no top-0.5 % cut); "strict" = tighter performance-ratio window and higher solar elevation.
QC = {"base": dict(pr=(0.3, 1.25), top=0.995, elev=5.0),
      "minimal": dict(pr=(0.0, 2.0), top=1.0, elev=5.0),
      "strict": dict(pr=(0.5, 1.15), top=0.99, elev=10.0)}


def hourly_path(sid, ext=False):
    if ext:
        return os.path.join(DATA, "pvdaq_ext", f"hourly_{sid}.csv")
    if OPEN_ONLY and sid >= 9000:
        raise RuntimeError(f"open-only mode: restricted unit {sid} requested")
    return os.path.join(RESTR, "crh", f"hourly_{sid}.csv") if sid >= 9000 else os.path.join(DATA, "pvdaq_hourly", f"hourly_{sid}.csv")


def load(sid, kw_override=None, qc="base", ext=False, need_tmod=True):
    """Hourly table for one unit. ext=True reads the external hold-out set (module temperature optional)."""
    m = (META_EXT if ext else META)[str(sid)]
    Q = QC[qc]
    h = pd.read_csv(hourly_path(sid, ext), index_col=0, parse_dates=True)
    e = pd.read_csv(os.path.join(DATA, "era5", f"{sid}.csv"), parse_dates=["time"]).set_index("time")
    inst = e[["temperature_2m", "wind_speed_10m"]]
    inst = (inst + inst.shift(-1)) / 2  # instantaneous hh:00 values -> hour-beginning interval mean
    h = h.join(inst, how="inner")
    h["ws"] = h["wind_speed_10m"]
    bad = h["tamb"].isna() | (h["tamb"] < -45) | (h["tamb"] > 55) | ((h["tamb"] - h["temperature_2m"]).abs() > 10)
    h["ta"] = np.where(bad, h["temperature_2m"], h["tamb"])
    kw = kw_override or m["kw"]
    h["pn"] = h["p"] / (kw * 1000.0)
    need_tmod = need_tmod and not ext
    h = h.dropna(subset=["poa", "pn", "ta", "ws"] + (["tmod"] if need_tmod else []))
    tm_ok = h.tmod.between(-30, 90) if need_tmod else pd.Series(True, index=h.index)
    q = (h.poa.between(50, 1400) & h.pn.between(0, 1.3 if kw_override is None else 50) & tm_ok
         & (h.pn / (h.poa / 1000)).between(*(Q["pr"] if kw_override is None else (0, 1e9))))
    h = h[q]
    if Q["top"] < 1:
        h = h[h.pn < h.pn.quantile(Q["top"])]
    t = h.index.tz_localize("UTC") + pd.Timedelta(minutes=30)
    sp = pvlib.solarposition.get_solarposition(t, m["lat"], m["lon"])
    h = h[sp["apparent_elevation"].values > Q["elev"]].copy()
    h["day"] = h.index.normalize()
    return h


def daylight_hours(sid, start, end, ext=False, elev=5.0):
    """Number of hours with solar elevation > elev between start and end (for data-coverage reporting)."""
    m = (META_EXT if ext else META)[str(sid)]
    t = pd.date_range(start, end, freq="1h", tz="UTC") + pd.Timedelta(minutes=30)
    sp = pvlib.solarposition.get_solarposition(t, m["lat"], m["lon"])
    return int((sp["apparent_elevation"].values > elev).sum())


def effective_kw(sid):
    """For L2-only units: a constant that makes p/(kw G/1000) ~ 1 (any constant works within one unit)."""
    m = META[str(sid)]
    h = pd.read_csv(hourly_path(sid), index_col=0, parse_dates=True)
    d = h[(h.poa > 600) & (h.poa < 1000)]
    return float((d.p / (d.poa / 1000)).median() / 1000.0)


def tm_faiman(P, g, ta, ws):
    return ta + g / (P["u0"] + P["u1"] * ws)


def p_model(P, g, tm):
    x = np.log(np.clip(g, 1, None) / 1000.0)
    return P["k"] * g / 1000.0 * (1 + P["gamma"] * (tm - 25.0)) * (1 + P["a"] * x)


def fit(h):
    th = least_squares(lambda p: tm_faiman(dict(u0=p[0], u1=p[1]), h.poa, h.ta, h.ws) - h.tmod, [25, 6],
                       bounds=([5, 0], [80, 30])).x
    el = least_squares(lambda p: p_model(dict(k=p[0], gamma=p[1], a=p[2]), h.poa, h.tmod) - h.pn, [0.9, -0.004, 0.0],
                       bounds=([0.05, -0.008, -0.3], [50, 0.0, 0.3])).x
    return dict(u0=th[0], u1=th[1], k=el[0], gamma=el[1], a=el[2])


def predict(P, h, tm=None):
    if tm is None:
        tm = tm_faiman(P, h.poa, h.ta, h.ws)
    return p_model(P, h.poa, tm)


def daily(h, pred):
    """Daily measured and predicted energy over the SAME valid hours."""
    d = pd.DataFrame({"E": h.pn.values, "P": np.asarray(pred), "day": h.day.values})
    g = d.groupby("day").agg(E=("E", "sum"), P=("P", "sum"), n=("E", "size"))
    return g[(g.n >= DAY_MIN_HOURS) & (g.E > 0) & (g.P > 0)]


def sigma_k(g, ks):
    """Seasonal window variance of a unit's own in-sample daily series: var of ln(window ratio / total ratio)."""
    r_all = g.E.sum() / g.P.sum()
    out = {}
    for k in ks:
        idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
        gg = g.reindex(idx)
        vals = []
        for i in range(0, len(idx) - k + 1, 1):
            w = gg.iloc[i:i + k].dropna()
            if len(w) < 0.6 * k: continue
            vals.append(np.log((w.E.sum() / w.P.sum()) / r_all))
        out[k] = float(np.var(vals)) if len(vals) > 5 else np.nan
    return out


def windows(g, k):
    """All k-day calendar windows with >= 60 % valid days: yields (window_days_index, rest_index)."""
    idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
    for i in range(0, len(idx) - k + 1):
        days = idx[i:i + k]
        w = g.index.intersection(days)
        if len(w) < 0.6 * k: continue
        yield idx[i], w, g.index.difference(w)


def strategies(g, k, m, tau2, s2):
    """Errors of the four recalibration strategies for every window (relative annual-energy error on the rest)."""
    rows = []
    wgt = tau2 / (tau2 + s2) if np.isfinite(s2) else 1.0
    for start, w, rest in windows(g, k):
        Ew, Pw = g.loc[w, "E"].sum(), g.loc[w, "P"].sum()
        Er, Pr = g.loc[rest, "E"].sum(), g.loc[rest, "P"].sum()
        if Pw <= 0 or Er <= 0: continue
        lc = np.log(Ew / Pw)
        c = {"never": 1.0, "always": np.exp(lc),
             "threshold": np.exp(lc) if abs(lc - m) > 2 * np.sqrt(s2) else 1.0,
             "shrink": np.exp(m + wgt * (lc - m))}
        rows.append(dict(start=start, k=k, ln_c_hat=lc, w=wgt, **{f"e_{s}": c[s] * Pr / Er - 1 for s in c}))
    return pd.DataFrame(rows)

