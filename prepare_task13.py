"""Download and/or verify the IEA PVPS Task 13 module validation data (level L1) in data/iea_t13/.

The files are not redistributed with this repository: the PVPMC/SUPSI pages state no redistribution licence.
Dataset page: https://pvpmc.sandia.gov/datasets/iea-pvps-task-13-module-validation-dataset/
Each file is served by https://pvpmc.sandia.gov/download/<ID>/ and is stored here under the fixed name below
(no unzipping is needed: the monthly files are semicolon-separated text, the characterization file is an Excel
workbook (.xlsx content, read with openpyxl), the report is a PDF and is not used by the analysis).

Usage (from the repository root):
    python scripts/prepare_task13.py             # verify the files already in data/iea_t13/
    python scripts/prepare_task13.py --download  # download missing files, then verify
Manual route: download each file from the dataset page (or the URLs below), save it as data/iea_t13/<name>
and run the verification. Exit code 0 only if every required file is present with the expected SHA-256.
The SHA-256 values are those of the files used for the reported results (downloaded 2026-12-11). If PVPMC
replaces a file, the check fails; the analysis can still be run, but the L1 results may then differ.
"""
import hashlib, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "data", "iea_t13")
URL = "https://pvpmc.sandia.gov/download/{}/"

# name in data/iea_t13/ -> (PVPMC download ID, SHA-256, required by the analysis)
FILES = {
    "characterization__characterization": (3973, "22a6ae417ebda8738be107013aa0859fbda7f34d0e77ad9373a60d1a58c0780d", True),
    "2018_07__2018_07": (3976, "40d84aaea31995b619dcd86fdd2a42d5ae0c35e75b53fe4bad3cd5369f858a4b", True),
    "2018_08__2018_08": (3978, "7d60fef02c0ee3bc79fc45a8dccadf651410a40e5c69b5c376e9f322dd2c7078", True),
    "2018_09__2018_09": (3980, "70a4dfb83b0683cb9798d281a3d40218919b7c9728c38c84b68248b30dd77c99", True),
    "2018_10__2018_10": (3983, "bfb2abb07102c21f1768b45c767a1d38b8f27ec244dceaa3174961c328de8ca2", True),
    "2018_11__2018_11": (4014, "b892f2c27b4cc4fdce41e49cf6773b0e07eb3680ea07faf1d0ba7e4c00ff77ea", True),
    "2018_12__2018_12": (4018, "ae8529c2df0fe6c1c2b6cbdc439bf8fce8c8166f39a1364d1c5fbc5795aa1ab8", True),
    "2019_01__2019_01": (4022, "9240ad21d8a4c529ff73889291f350feda05fa49198f59ed0ed7f420a8acbcd1", True),
    "2019_02__2019_02": (4025, "5d9052381abe2a4ef5dc1a7719037dd0c4580477a6ae3c5fd662e53aa16dc896", True),
    "2019_03__2019_03": (4029, "3bed31381767e2150379da41e0a178ef506e80ff9b367acf2bb48e013054e36d", True),
    "2019_04__2019_04": (4033, "420ffbd8b1ba5ecf2cb00b7df9de1a0c2bcb14fb1544cf5978a3dff799e01ce2", True),
    "2019_05__2019_05": (4037, "cf766fab6630400a52bc083d56fd438a16ae79a54cf237e5e0f87ec6ebcb4d06", True),
    "2019_06__2019_06": (4039, "b73de2ca0993b3faa62ae94a8961cb98ced0680cdaf27fed104711a4a1aa0f4e", True),
    "report__report": (3773, "21cf9b5a8e0c207dca3823756f87668b523de6343c42cf6709ac1168cd571c3e", False),
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify(quiet=False):
    """Return a list of problems with the required files (empty list = ready)."""
    probs = []
    for name, (i, h, req) in FILES.items():
        p = os.path.join(DIR, name)
        if not os.path.exists(p):
            if req:
                probs.append(f"missing  data/iea_t13/{name}  (download {URL.format(i)})")
            continue
        got = sha256(p)
        if got != h:
            msg = f"checksum data/iea_t13/{name}: {got[:16]}... expected {h[:16]}..."
            if req:
                probs.append(msg)
            elif not quiet:
                print("note (not required):", msg)
    return probs


def download():
    import requests
    os.makedirs(DIR, exist_ok=True)
    s = requests.Session(); s.headers["User-Agent"] = "research-client"
    for name, (i, h, req) in FILES.items():
        p = os.path.join(DIR, name)
        if os.path.exists(p) and sha256(p) == h:
            continue
        for attempt in range(4):
            try:
                r = s.get(URL.format(i), timeout=(20, 300)); r.raise_for_status()
                open(p, "wb").write(r.content)
                print(f"{name}: {len(r.content)} bytes", flush=True)
                break
            except Exception as e:  # network errors: retry, then leave the file missing
                print(f"{name}: attempt {attempt + 1} failed ({str(e)[:80]})", flush=True)
                time.sleep(10)


if __name__ == "__main__":
    if "--download" in sys.argv:
        download()
    probs = verify()
    if probs:
        print("Task 13 data NOT ready:\n  " + "\n  ".join(probs))
        print("Fix: python scripts/prepare_task13.py --download, or download the files manually (see this script's "
              "docstring). Without Task 13, run: python run_open_analysis.py --no-l1")
        sys.exit(1)
    print(f"Task 13 data ready: {sum(r for _, _, r in FILES.values())} required files verified in data/iea_t13/")
