"""Data preparation and check (step 1 of run_all.sh): loads every dataset once, checks the official record counts,
builds the CIC-IDS2017 cleaning cache (so that the GPU workers do not each parse the raw CSV files), checks the
cross-dataset schemas and writes a report.

    python -m gcids.prepare_data [--data data] [--out runs/data_check.txt]
Exit code 1 if NSL-KDD or UNSW-NB15 (required) is missing or wrong; CIC-IDS2017 is optional.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

from .data import DATASETS, available, load_raw, prepare


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/data_check.txt")
    ap.add_argument("--lax", action="store_true", help="tests only: do not check the official record counts")
    a = ap.parse_args(argv)
    lines, ok_req = [f"data check {time.strftime('%Y-%m-%d %H:%M:%S')}  (data root: {Path(a.data).resolve()})"], True
    have = []
    for name in DATASETS:
        if not available(name, a.data):
            lines.append(f"[{'MISSING' if name != 'cicids2017' else 'absent '}] {name}"
                         + ("  (required)" if name != "cicids2017" else "  (optional: E6/E7/E8 will be skipped)"))
            ok_req &= name == "cicids2017"
            continue
        t0 = time.time()
        try:
            raw = load_raw(name, a.data, not a.lax)
            sp = prepare(name, a.data, seed=42, strict_counts=not a.lax)
            lines.append(f"[OK     ] {name}: train {len(raw.train)} / test {len(raw.test)} records, {sp.dim} input dims, "
                         f"classes {sp.class_names}, rare {[sp.class_names[i] for i in sp.rare_ids]} ({time.time() - t0:.0f}s)")
            lines += [f"          note: {n}" for n in raw.notes]
            lines.append("          test counts: " + ", ".join(f"{c} {n}" for c, n in zip(sp.class_names, sp.counts('te'))))
            if name == "cicids2017":
                m = raw.meta
                lines.append(f"          protocol column: {m['has_proto']}, destination port: {m['has_dport']}, "
                             f"IP columns: {m['has_same']}")
            have.append(name)
        except Exception as e:  # noqa: BLE001
            lines.append(f"[ERROR  ] {name}: {e!r}")
            lines.append(traceback.format_exc())
            ok_req &= name == "cicids2017"
    for s in have:
        for t in have:
            if s == t:
                continue
            x = f"x_{s}2{t}"
            try:
                sp = prepare(x, a.data, seed=42, strict_counts=not a.lax)
                lines.append(f"[OK     ] {x}: {sp.dim} dims {sp.feature_names[:4]}..., train {len(sp.y_tr)}, target test "
                             f"{len(sp.y_te)} (attack share {sp.y_te.mean():.2f}), in-domain test {len(sp.extra['in_domain'][1])}")
            except Exception as e:  # noqa: BLE001
                lines.append(f"[ERROR  ] {x}: {e!r}")
    txt = "\n".join(lines)
    print(txt)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(txt + "\n")
    return 0 if ok_req else 1


if __name__ == "__main__":
    sys.exit(main())
