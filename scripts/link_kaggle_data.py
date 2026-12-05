"""Find the dataset files anywhere under --input (default /kaggle/input) and symlink them into data/ with the names
gc-ids expects. Prints what was found / missing. Safe to re-run.

    python scripts/link_kaggle_data.py [--input ~/datasets] [--data data] [--cic-dir /path/to/one/CIC-IDS2017/version]

CIC-IDS2017 (optional third dataset): every CSV/parquet file of ONE version is linked into data/cicids2017/src/.
If several versions are found (e.g. MachineLearningCVE and TrafficLabelling), the one with protocol and IP columns
(TrafficLabelling / GeneratedLabelledFlows) is preferred; override with --cic-dir or the CIC_DIR environment variable.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

WANT = {
    "nslkdd": ["KDDTrain+.txt", "KDDTest+.txt"],
    "unswnb15": ["UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv"],
}
CIC_HINTS = ("workinghours", "pcap_iscx", "cicids2017", "cic-ids-2017", "cic_ids_2017", "cic-ids2017", "ids2017",
             "no-metadata", "monday", "tuesday", "wednesday", "thursday", "friday")
EXCLUDE = ("kdd", "unsw", "nb15")
PREFER = ("trafficlabelling", "generatedlabelledflows", "improved", "engelen", "machinelearningcve", "machinelearningcsv")


def _link(dst: Path, src: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src.resolve())


def _zips(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.zip") if p.is_file()) if root.exists() else []


def _extract_member(root: Path, name: str, dst: Path) -> Path | None:
    """Datasets downloaded as .zip and not unpacked: extract the member called ``name`` (any folder inside the zip)."""
    import shutil
    import zipfile
    for z in _zips(root):
        try:
            with zipfile.ZipFile(z) as zf:
                for m in zf.namelist():
                    if Path(m).name.lower() == name.lower():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        tmp = dst.with_suffix(dst.suffix + ".part")
                        with zf.open(m) as src, open(tmp, "wb") as out:
                            shutil.copyfileobj(src, out)
                        tmp.replace(dst)
                        return z
        except zipfile.BadZipFile:
            continue
    return None


def _extract_cic(root: Path, data: Path) -> dict[Path, list[Path]]:
    import zipfile
    out: dict[Path, list[Path]] = {}
    for z in _zips(root):
        try:
            with zipfile.ZipFile(z) as zf:
                mem = [m for m in zf.namelist() if m.lower().endswith((".csv", ".parquet"))
                       and not any(e in Path(m).name.lower() for e in EXCLUDE)
                       and any(h in (z.name + "/" + m).lower() for h in CIC_HINTS)]
                if not mem:
                    continue
                d = data / "cicids2017" / "extracted" / z.stem
                print(f"INFO    extracting {len(mem)} CIC-IDS2017 files from {z} (one time)")
                zf.extractall(d, members=mem)
                for m in mem:
                    out.setdefault((d / m).parent, []).append(d / m)
        except zipfile.BadZipFile:
            continue
    return out


def find_cic(root: Path) -> dict[Path, list[Path]]:
    by_dir: dict[Path, list[Path]] = {}
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in (".csv", ".parquet"):
            continue
        full = str(p).lower()
        if any(e in p.name.lower() for e in EXCLUDE) or "/data/cicids2017/" in full:
            continue
        if any(h in full for h in CIC_HINTS):
            by_dir.setdefault(p.parent, []).append(p)
    return by_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/kaggle/input")
    ap.add_argument("--data", default="data")
    ap.add_argument("--cic-dir", default=os.environ.get("CIC_DIR"))
    a = ap.parse_args()
    root, data = Path(a.input).expanduser(), Path(a.data)
    if not root.exists():
        print(f"MISSING input folder {root}")
    for ds, files in WANT.items():
        (data / ds).mkdir(parents=True, exist_ok=True)
        for f in files:
            dst = data / ds / f
            if dst.exists() and not dst.is_symlink():
                print(f"OK      {ds}/{f} (file already in data/)")
                continue
            hits = [p for p in root.rglob("*") if p.name.lower() == f.lower()] if root.exists() else []
            if hits:
                _link(dst, hits[0])
                print(f"OK      {ds}/{f} <- {hits[0]}")
            elif dst.exists():
                print(f"OK      {ds}/{f} (existing link)")
            elif (z := _extract_member(root, f, dst)) is not None:
                print(f"OK      {ds}/{f} <- extracted from {z}")
            else:
                print(f"MISSING {ds}/{f}   (searched {root} and every .zip in it)")
    # ---- CIC-IDS2017
    cdst = data / "cicids2017" / "src"
    old = data / "cicids2017" / "MachineLearningCVE"          # link made by the round-1 version of this script
    if old.is_symlink():
        old.unlink()
    if a.cic_dir:
        d = Path(a.cic_dir).expanduser()
        cands = {d: [p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in (".csv", ".parquet")]}
    else:
        cands = find_cic(root) if root.exists() else {}
        ext = data / "cicids2017" / "extracted"
        if not cands and ext.exists():
            cands = {p.parent: [] for p in ext.rglob("*") if p.suffix.lower() in (".csv", ".parquet")}
            for p in ext.rglob("*"):
                if p.suffix.lower() in (".csv", ".parquet"):
                    cands[p.parent].append(p)
        if not cands:
            cands = _extract_cic(root, data)
    if not cands:
        have = cdst.exists() and any(cdst.iterdir())
        print("OK      cicids2017 (existing links)" if have else
              "INFO    CIC-IDS2017 not found (optional third dataset; E6/E7/E8 are skipped until it is there)")
        return

    def rank(d: Path) -> tuple:
        s = str(d).lower().replace("_", "").replace("-", "")
        return (next((i for i, k in enumerate(PREFER) if k in s), len(PREFER)), -len(cands[d]), str(d))

    dirs = sorted(cands, key=rank)
    if len(dirs) > 1:
        print("NOTE    several CIC-IDS2017 folders found - using ONLY the first (set CIC_DIR=... to choose another):")
        for d in dirs:
            print(f"          {'*' if d == dirs[0] else ' '} {d}  ({len(cands[d])} files)")
    if cdst.exists():
        for old in cdst.iterdir():
            if old.is_symlink():
                old.unlink()
    cdst.mkdir(parents=True, exist_ok=True)
    for f in sorted(cands[dirs[0]]):
        _link(cdst / f.name, f)
    print(f"OK      cicids2017 <- {dirs[0]} ({len(cands[dirs[0]])} files)")


if __name__ == "__main__":
    main()
