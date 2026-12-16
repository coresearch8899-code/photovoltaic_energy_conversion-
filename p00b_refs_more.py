import requests, json
S = requests.Session(); S.headers["User-Agent"] = "ecgb-reference-check/1.0"
for doi in ["10.25984/1846021", "10.5281/zenodo.7970649", "10.1016/j.solener.2014.05.037", "10.1002/pip.1182", "10.1002/pip.3763",
            "10.1109/TII.2025.3578119", "10.1038/s41598-022-18516-x", "10.1002/pip.3397", "10.2172/919131", "10.2172/1158421"]:
    r = S.get(f"https://api.crossref.org/works/{doi}", timeout=30)
    if r.status_code == 200:
        m = r.json()["message"]
        print(doi, "|", (m.get("title") or [""])[0][:80], "|", (m.get("container-title") or [""])[0][:40], "| vol", m.get("volume"), "issue", m.get("issue"),
              "page", m.get("page") or m.get("article-number"), "| issued", m.get("issued", {}).get("date-parts"), "| pub-print", m.get("published-print", {}).get("date-parts"),
              "|", [a.get("family") for a in m.get("author", [])][:8])
    else:
        h = S.head(f"https://doi.org/{doi}", allow_redirects=False, timeout=30)
        print(doi, "crossref", r.status_code, "doi.org", h.status_code, h.headers.get("location"))
r = S.get("https://api.crossref.org/works", params={"query.bibliographic": "Dirnberger impact of solar spectral irradiance on the yield of different PV technologies", "rows": 3}, timeout=30)
for i in r.json()["message"]["items"]:
    print("Q", i["DOI"], (i.get("title") or [""])[0][:90], (i.get("container-title") or [""])[0][:30], i.get("issued", {}).get("date-parts"))
