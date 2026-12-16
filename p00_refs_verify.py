"""Verify candidate references against Crossref (DOI resolves; title/authors/year/journal recorded).
Writes work/refs_verified.json. Only verified entries are cited in the manuscript."""
import json, os, time, requests
import ecgb_core as C

S = requests.Session(); S.headers["User-Agent"] = "ecgb-reference-check/1.0 (mailto:not-provided)"
DOIS = {
    "faiman2008": "10.1002/pip.813",
    "hersbach2020": "10.1002/qj.3803",
    "holmgren2018": "10.21105/joss.00884",
    "meyer2021": "10.1111/2041-210X.13650",
    "efron1975": "10.1080/01621459.1975.10479864",
    "mayer2021": "10.1016/j.apenergy.2020.116239",
    "huld2015": "10.3390/en8065159",
    "jordan2013": "10.1002/pip.1182",
    "chen2016": "10.1145/2939672.2939785",
    "yuan2026": "10.1002/ese3.70687",
    "skoplaki2009": "10.1016/j.renene.2008.04.009",
    "dirnberger2015": "10.1016/j.solmat.2014.09.022",
}
QUERIES = {
    "deville2024": "Open-source photovoltaic model pipeline validation against well-characterized system data",
    "pvdaq": "Photovoltaic Data Acquisition PVDAQ Public Datasets",
    "t13climatic": "Climatic rating of photovoltaic modules different technologies for various operating conditions",
    "driesse2022": "PV module operating temperature model equivalence and parameter translation",
    "qu_datn": "transferable framework of PV power forecasting for cross-regional distributed PV systems domain adversarial temporal network",
    "sarmas2022": "transfer learning strategies for solar power forecasting under data scarcity",
    "lindig2021": "International collaboration framework for the calculation of performance loss rates data quality benchmarks",
    "king2004": "Photovoltaic array performance model",
    "dobos2014": "PVWatts version 5 manual",
    "mohammad2023": "photovoltaic module temperature models comparison outdoor validation review",
    "theristis2018": "Energy yield in photovoltaic systems spectral",
    "kurtz_soiling": "soiling losses photovoltaic review seasonal",
    "openmeteo": "Open-Meteo.com Weather API",
    "barry2020": "Impact of wind on PV module temperature",
}
out = {}
for k, doi in DOIS.items():
    r = S.get(f"https://api.crossref.org/works/{doi}", timeout=30)
    if r.status_code != 200:
        out[k] = {"doi": doi, "verified": False, "status": r.status_code}; print(k, "NOT FOUND", doi); continue
    m = r.json()["message"]
    out[k] = {"doi": doi, "verified": True, "title": (m.get("title") or [""])[0], "journal": (m.get("container-title") or [""])[0],
              "year": (m.get("issued", {}).get("date-parts") or [[None]])[0][0], "volume": m.get("volume"), "page": m.get("page") or m.get("article-number"),
              "authors": [f"{a.get('family', '')}, {a.get('given', '')}" for a in m.get("author", [])]}
    print(k, out[k]["year"], out[k]["journal"][:40], "|", out[k]["title"][:90]); time.sleep(0.3)
for k, q in QUERIES.items():
    r = S.get("https://api.crossref.org/works", params={"query.bibliographic": q, "rows": 3}, timeout=30)
    items = r.json()["message"]["items"] if r.status_code == 200 else []
    out[k] = {"query": q, "verified": False, "candidates": [
        {"doi": i.get("DOI"), "title": (i.get("title") or [""])[0], "journal": (i.get("container-title") or [""])[0],
         "year": (i.get("issued", {}).get("date-parts") or [[None]])[0][0], "authors": [a.get("family", "") for a in i.get("author", [])][:6]} for i in items]}
    print("Q", k); [print("   ", c["year"], c["doi"], c["journal"][:30], "|", c["title"][:90], c["authors"][:3]) for c in out[k]["candidates"]]
    time.sleep(0.3)
json.dump(out, open(os.path.join(C.WORK, "refs_crossref_raw.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
