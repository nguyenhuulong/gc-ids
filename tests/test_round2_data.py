"""CIC-IDS2017 loader (three public formats), three-dataset cross schema, dataset availability and the queue's
skip / give-up logic. Uses small synthetic files only."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from gcids import data as D

LAB_MLCVE = ["BENIGN"] * 60 + ["DoS Hulk"] * 20 + ["PortScan"] * 15 + ["Web Attack \x96 Brute Force"] * 8 + ["Bot"] * 7 + ["Heartbleed"] * 2


def _flows(n, rng):
    return {"Flow Duration": rng.randint(0, 5_000_000, n), "Total Fwd Packets": rng.randint(1, 50, n),
            "Total Length of Fwd Packets": rng.randint(0, 10_000, n), "Total Length of Bwd Packets": rng.randint(0, 50_000, n),
            "Fwd Header Length": rng.randint(20, 400, n), "Flow Bytes/s": rng.rand(n) * 1e6, "Const": np.ones(n)}


def write_mlcve(d, rng):
    n = len(LAB_MLCVE)
    df = pd.DataFrame({" Destination Port": rng.choice([80, 443, 22, 21, 5555], n), **{" " + k: v for k, v in _flows(n, rng).items()}})
    df[" Fwd Header Length.1"] = df[" Fwd Header Length"]
    df.loc[3, " Flow Bytes/s"] = np.inf
    df[" Label"] = LAB_MLCVE
    d.mkdir(parents=True, exist_ok=True)
    df.iloc[:70].to_csv(d / "Monday-WorkingHours.pcap_ISCX.csv", index=False, encoding="latin1")
    df.iloc[70:].to_csv(d / "Friday-WorkingHours.pcap_ISCX.csv", index=False, encoding="latin1")


def write_traffic(d, rng):
    labs = ["BENIGN"] * 60 + ["DDoS"] * 20 + ["FTP-Patator"] * 15 + ["SSH-Patator - Attempted"] * 5 + ["Infiltration - Portscan"] * 6
    n = len(labs)
    df = pd.DataFrame({"Flow ID": [f"id{i}" for i in range(n)], "Src IP": ["1.1.1.1"] * n,
                       "Dst IP": ["1.1.1.1"] * 3 + ["2.2.2.2"] * (n - 3), "Src Port": [80] * 3 + list(rng.randint(1000, 60000, n - 3)),
                       "Dst Port": rng.choice([80, 53, 25], n), "Protocol": rng.choice([6, 17], n), "Timestamp": ["x"] * n,
                       **_flows(n, rng), "Label": labs})
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "Tuesday-WorkingHours.csv", index=False)


def test_cic_family_mapping():
    assert D.cic_family("Web Attack - Brute Force") == "WebAttack"
    assert D.cic_family("FTP-Patator") == "BruteForce"
    assert D.cic_family("DoS slowloris") == "DoS" and D.cic_family("DDoS") == "DDoS"
    assert D.cic_family("Infiltration - Portscan") == "Infiltration"
    assert D.cic_family("SSH-Patator - Attempted") is None and D.cic_family(float("nan")) is None
    assert D.cic_family("Botnet") == "Bot" and D.cic_family("Web Attacks") == "WebAttack"
    assert D.cic_family("Port Scanning") == "PortScan" and D.cic_family("Normal Traffic") == "BENIGN"
    with pytest.raises(ValueError):
        D.cic_family("something new")


@pytest.mark.parametrize("fmt", ["mlcve", "traffic"])
def test_cic_loader_formats(tmp_path, fmt):
    rng = np.random.RandomState(0)
    root = tmp_path / "cicids2017"
    (write_mlcve if fmt == "mlcve" else write_traffic)(root / "src", rng)
    raw = D.load_cicids2017(root, min_class=5, cap_benign=40, cap_attack=12)
    feats = [c for c in raw.train.columns if not c.startswith("__")]
    assert not {"flowid", "srcip", "dstip", "timestamp", "label", "srcport"} & set(feats)
    assert "const" not in feats and "fwdheaderlength1" not in feats
    assert raw.class_names[0] == "BENIGN"
    allc = pd.concat([raw.train, raw.test])["__y__"].value_counts()
    assert allc["BENIGN"] <= 40 and all(v <= 12 for k, v in allc.items() if k != "BENIGN")
    assert "Heartbleed" not in allc and not any("ttempt" in k for k in allc.index)
    assert np.isfinite(raw.train[feats].to_numpy(dtype=float)).all()
    assert (root / "_cache").exists()
    raw2 = D.load_cicids2017(root, min_class=5, cap_benign=40, cap_attack=12)      # cache hit, identical split
    pd.testing.assert_frame_equal(raw.test, raw2.test)
    assert raw.meta["has_proto"] == (fmt == "traffic") and raw.meta["has_same"] == (fmt == "traffic")
    x = D._x_frame(raw.train, "cicids2017")
    assert set(x["__y__"]) <= {"Normal", "Attack"} and ("proto" in x) == (fmt == "traffic")
    assert x["duration"].max() < np.log1p(10)          # microseconds -> seconds
    if fmt == "traffic":
        assert set(x["service"]) <= {"http", "dns", "smtp", "other"}


def _write_nsl(d, rng, n=200):
    d.mkdir(parents=True, exist_ok=True)
    for fn in ("KDDTrain+.txt", "KDDTest+.txt"):
        rows = []
        for i in range(n):
            lab = ["normal", "neptune", "satan", "guess_passwd", "rootkit"][i % 5]
            num = list(rng.randint(0, 100, 37))
            rows.append([rng.randint(0, 100), ["tcp", "udp", "icmp"][i % 3], ["http", "ftp", "private"][i % 3], "SF",
                         *num, lab, rng.randint(0, 22)])
        pd.DataFrame(rows).to_csv(d / fn, header=False, index=False)


def test_cross_with_cic_and_availability(tmp_path):
    rng = np.random.RandomState(1)
    write_mlcve(tmp_path / "cicids2017" / "src", rng)
    _write_nsl(tmp_path / "nslkdd", rng)
    assert D.available("cicids2017", tmp_path) and D.available("nslkdd", tmp_path)
    assert not D.available("unswnb15", tmp_path) and not D.available("x_unswnb152cicids2017", tmp_path)
    assert D.parse_cross("x_cicids20172unswnb15") == ("cicids2017", "unswnb15")
    assert D.parse_cross("x_unswnb152cicids2017") == ("unswnb15", "cicids2017")
    assert D.parse_cross("x_nslkdd2nslkdd") is None
    orig = D.CIC_DEFAULTS.copy()
    D.CIC_DEFAULTS.update(min_class=5, cap_benign=40, cap_attack=12)
    try:
        for name in ("x_nslkdd2cicids2017", "x_cicids20172nslkdd"):
            raw = D.load_cross(*D.parse_cross(name), tmp_path, strict_counts=False)
            assert raw.cat_cols == ["service"]          # MachineLearningCVE has no Protocol column -> proto dropped
            assert list(raw.train.columns) == list(raw.test.columns) == list(raw.extra_tests["in_domain"].columns)
    finally:
        D.CIC_DEFAULTS.clear(); D.CIC_DEFAULTS.update(orig)


def test_queue_skips_missing_and_gives_up(tmp_path, monkeypatch):
    from gcids import queue as Q
    plan = {"name": "t", "data_root": str(tmp_path / "nodata"), "run_dir": str(tmp_path / "runs"), "max_attempts": 2,
            "groups": [{"name": "g", "datasets": ["toy", "cicids2017"], "seeds": [1], "variants": ["S0"],
                        "budget": "configs/smoke.yaml"}]}
    pf = tmp_path / "plan.yaml"
    import yaml
    pf.write_text(yaml.safe_dump(plan))
    p = Q.load_plan(pf)
    ok, missing = Q._usable(p, Q.expand(p))
    assert [c["dataset"] for c in ok] == ["toy"] and missing == ["cicids2017"]
    root = p["_root"]
    assert Q._add_fail(root, "abc", 1) == 1 and Q._add_fail(root, "abc", 1) == 2
    assert Q._fails(root)["abc"]["n"] == 2


def test_round2_analysis_on_archive(tmp_path):
    """The pre-registered analysis runs on the Kaggle archives alone (no 4090 results yet)."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("calc_round2", Path("analysis/calc_round2.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if not Path("results_archive/round2_kaggle_B/results/raw").exists():
        pytest.skip("archive not present")
    m.main(["--archive", "results_archive", "--runs", str(tmp_path / "none"), "--out", str(tmp_path / "an")])
    N = json.loads((tmp_path / "an" / "numbers_round2.json").read_text())
    assert set(N["H6"]) == {"x_nslkdd2unswnb15", "x_unswnb152nslkdd"}
    assert N["H6"]["x_nslkdd2unswnb15"]["all_degrade"] is True
    assert "nslkdd" in N["H1"] and N["H2"] == {}
    assert (tmp_path / "an" / "report_round2.md").read_text().startswith("# Round-2 analysis")
