"""Download the public datasets into DIR (default ~/datasets) and verify them. Safe to re-run: a dataset that is
already present and verified is not downloaded again.

    python scripts/download_data.py [--dir ~/datasets] [--only nslkdd unswnb15 cicids2017]

Sources, tried in order until one passes the check (official record counts / label column):
  NSL-KDD      1. GitHub mirror defcom17/NSL_KDD (KDDTrain+.txt 125,973 rows, KDDTest+.txt 22,544 rows)
               2. Kaggle dataset hassan06/nslkdd                                       (needs a Kaggle API token)
  UNSW-NB15    1. Kaggle dataset mrwellsdavid/unsw-nb15 (official partition CSVs)        (needs a Kaggle API token)
               2. Hugging Face mirror Mireu-Lab/UNSW-NB15 (train.csv / test.csv), accepted only if the row counts
                  are the official 175,341 / 82,332
  CIC-IDS2017  1. Kaggle dataset chethuhn/network-intrusion-dataset (MachineLearningCVE CSVs) (needs a Kaggle token)
               (optional third dataset; the official copy needs the UNB form: https://www.unb.ca/cic/datasets/ids-2017.html)

Kaggle API token: kaggle.com -> Settings -> API -> "Create New Token" -> save kaggle.json as ~/.kaggle/kaggle.json
(chmod 600), or export KAGGLE_USERNAME and KAGGLE_KEY.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

NSL_GH = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
UNSW_HF = "https://huggingface.co/datasets/Mireu-Lab/UNSW-NB15/resolve/main/"


def log(msg: str) -> None:
    print(msg, flush=True)


def fetch(url: str, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "gc-ids-downloader"})
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
                done += len(b)
                if total and (done % (50 << 20) < (1 << 20) or done == total):
                    log(f"    {dst.name}: {done / 2**20:.0f} / {total / 2**20:.0f} MB")
        tmp.replace(dst)
        return True
    except Exception as e:  # noqa: BLE001
        log(f"    failed: {url} ({e})")
        tmp.unlink(missing_ok=True)
        return False


def kaggle_ok() -> bool:
    has_tok = (Path.home() / ".kaggle" / "kaggle.json").exists() or ("KAGGLE_USERNAME" in os.environ and "KAGGLE_KEY" in os.environ) \
        or "KAGGLE_API_TOKEN" in os.environ
    if not has_tok:
        return False
    if shutil.which("kaggle") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle"], check=False)
    return shutil.which("kaggle") is not None


def kaggle_get(slug: str, dst: Path) -> bool:
    dst.mkdir(parents=True, exist_ok=True)
    log(f"    kaggle datasets download {slug} -> {dst}")
    r = subprocess.run(["kaggle", "datasets", "download", "-d", slug, "-p", str(dst), "--unzip"])
    for z in dst.glob("*.zip"):            # older CLI versions ignore --unzip for some datasets
        with zipfile.ZipFile(z) as zf:
            zf.extractall(dst)
        z.unlink()
    return r.returncode == 0


def rows(p: Path, header: bool) -> int:
    with open(p, "rb") as f:
        n = sum(1 for line in f if line.strip())
    return n - (1 if header else 0)


def find(d: Path, name: str) -> Path | None:
    hits = [p for p in d.rglob("*") if p.is_file() and p.name.lower() == name.lower()] if d.exists() else []
    return hits[0] if hits else None


# ------------------------------------------------------------------------------------------------ NSL-KDD
def nsl_check(d: Path) -> bool:
    a, b = find(d, "KDDTrain+.txt"), find(d, "KDDTest+.txt")
    return bool(a and b and rows(a, False) == 125973 and rows(b, False) == 22544)


def get_nsl(root: Path, use_kaggle: bool) -> bool:
    d = root / "nslkdd"
    if nsl_check(d):
        log("OK      NSL-KDD already present"); return True
    log("GET     NSL-KDD (GitHub mirror defcom17/NSL_KDD)")
    for f in ("KDDTrain+.txt", "KDDTest+.txt", "KDDTest-21.txt"):
        fetch(NSL_GH + f, d / f)
    if nsl_check(d):
        log("OK      NSL-KDD verified (125,973 / 22,544 records)"); return True
    if use_kaggle:
        log("GET     NSL-KDD (Kaggle hassan06/nslkdd)")
        kaggle_get("hassan06/nslkdd", d / "kaggle")
        if nsl_check(d):
            log("OK      NSL-KDD verified"); return True
    log("FAILED  NSL-KDD"); return False


# ------------------------------------------------------------------------------------------------ UNSW-NB15
def unsw_check(d: Path) -> bool:
    a, b = find(d, "UNSW_NB15_training-set.csv"), find(d, "UNSW_NB15_testing-set.csv")
    if not (a and b):
        return False
    n = sorted([rows(a, True), rows(b, True)])
    with open(a, encoding="latin1") as f:
        head = f.readline().lower()
    return n == [82332, 175341] and "attack_cat" in head


def get_unsw(root: Path, use_kaggle: bool) -> bool:
    d = root / "unswnb15"
    if unsw_check(d):
        log("OK      UNSW-NB15 already present"); return True
    if use_kaggle:
        log("GET     UNSW-NB15 (Kaggle mrwellsdavid/unsw-nb15)")
        kaggle_get("mrwellsdavid/unsw-nb15", d / "kaggle")
        if unsw_check(d):
            log("OK      UNSW-NB15 verified (175,341 / 82,332 records)"); return True
    log("GET     UNSW-NB15 (Hugging Face mirror Mireu-Lab/UNSW-NB15, accepted only with the official row counts)")
    m = d / "hf"
    if fetch(UNSW_HF + "train.csv", m / "train.csv") and fetch(UNSW_HF + "test.csv", m / "test.csv"):
        a, b = m / "train.csv", m / "test.csv"
        na, nb = rows(a, True), rows(b, True)
        if sorted([na, nb]) == [82332, 175341]:
            big, small = (a, b) if na > nb else (b, a)
            big.replace(m / "UNSW_NB15_training-set.csv")
            small.replace(m / "UNSW_NB15_testing-set.csv")
        else:
            log(f"    mirror rejected: {na} / {nb} rows (expected 175,341 / 82,332)")
    if unsw_check(d):
        log("OK      UNSW-NB15 verified (175,341 / 82,332 records)"); return True
    log("FAILED  UNSW-NB15" + ("" if use_kaggle else "  -> add a Kaggle API token (see the top of this script) and re-run"))
    return False


# ------------------------------------------------------------------------------------------------ CIC-IDS2017
def cic_check(d: Path) -> bool:
    fs = [p for p in d.rglob("*.csv")] if d.exists() else []
    return len(fs) >= 8 and sum(p.stat().st_size for p in fs) > 500 * 2**20


def get_cic(root: Path, use_kaggle: bool) -> bool:
    d = root / "cicids2017"
    if cic_check(d):
        log("OK      CIC-IDS2017 already present"); return True
    if not use_kaggle:
        log("SKIP    CIC-IDS2017 (optional): needs a Kaggle API token, or download MachineLearningCSV.zip from "
            "https://www.unb.ca/cic/datasets/ids-2017.html into " + str(d))
        return False
    log("GET     CIC-IDS2017 (Kaggle chethuhn/network-intrusion-dataset, MachineLearningCVE, ~230 MB)")
    kaggle_get("chethuhn/network-intrusion-dataset", d / "kaggle")
    if cic_check(d):
        log("OK      CIC-IDS2017 present"); return True
    log("FAILED  CIC-IDS2017 (optional; E6/E7/E8 will be skipped)"); return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=os.environ.get("DATA_SRC", str(Path.home() / "datasets")))
    ap.add_argument("--only", nargs="+", default=["nslkdd", "unswnb15", "cicids2017"])
    a = ap.parse_args(argv)
    root = Path(a.dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    kg = kaggle_ok()
    log(f"download folder: {root}   Kaggle API token: {'found' if kg else 'NOT found (Kaggle sources skipped)'}")
    ok = True
    if "nslkdd" in a.only:
        ok &= get_nsl(root, kg)
    if "unswnb15" in a.only:
        ok &= get_unsw(root, kg)
    if "cicids2017" in a.only:
        get_cic(root, kg)                      # optional
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
