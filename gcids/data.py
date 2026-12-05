"""Dataset loading and leak-free preprocessing.

Rules (SPEC section 1.2): the one-hot encoder, the min-max scaler (and the CIC log1p column choice) are fit on the
TRAIN part only (the 80% part of the official train set that remains after the seeded train/val split). Validation
and test are only transformed (and clipped to [0, 1]). Categories unseen in train become all-zeros.
"""
from __future__ import annotations

import glob
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from .utils import get_logger

log = get_logger()

# --------------------------------------------------------------------------------------------------------------
# NSL-KDD
# --------------------------------------------------------------------------------------------------------------
NSL_COLS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login",
    "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty_level",
]
NSL_CAT = ["protocol_type", "service", "flag"]
NSL_MAP = {"normal": "Normal"}
for _a in ["mailbomb", "back", "land", "neptune", "pod", "smurf", "teardrop", "apache2", "udpstorm", "processtable"]:
    NSL_MAP[_a] = "DoS"
for _a in ["ipsweep", "satan", "nmap", "portsweep", "mscan", "saint"]:
    NSL_MAP[_a] = "Probe"
for _a in ["guess_passwd", "ftp_write", "imap", "phf", "multihop", "warezmaster", "warezclient", "spy", "xlock",
           "xsnoop", "snmpguess", "snmpgetattack", "sendmail", "named", "worm"]:
    NSL_MAP[_a] = "R2L"
for _a in ["buffer_overflow", "loadmodule", "httptunnel", "rootkit", "perl", "sqlattack", "xterm", "ps"]:
    NSL_MAP[_a] = "U2R"
NSL_CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"]

UNSW_CLASSES = ["Normal", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance",
                "Shellcode", "Worms"]
UNSW_CAT = ["proto", "service", "state"]


@dataclass
class RawData:
    name: str
    train: pd.DataFrame           # features + "__y__" (string class name)
    test: pd.DataFrame
    cat_cols: list[str]
    class_names: list[str]
    log1p: bool = False
    notes: list[str] = field(default_factory=list)
    extra_tests: dict = field(default_factory=dict)   # name -> DataFrame (same columns as test), e.g. in-domain test
    meta: dict = field(default_factory=dict)          # dataset-level facts (e.g. NSL-KDD training subtypes)
    cat_categories: dict = field(default_factory=dict)  # fixed one-hot vocabularies (cross-dataset shared schema)


def _read_nsl_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=NSL_COLS)  # header=None: do NOT lose the first row
    lab = df["label"].astype(str).str.strip().str.lower().str.rstrip(".")
    unk = sorted(set(lab) - set(NSL_MAP))
    if unk:
        raise ValueError(f"Unmapped NSL-KDD labels in {path.name}: {unk}")
    df["__y__"] = lab.map(NSL_MAP)
    # meta columns (never used as features): attack subtype and the official difficulty level (KDDTest-21 = level < 21)
    df["__subtype__"] = lab.values
    df["__difficulty__"] = pd.to_numeric(df["difficulty_level"], errors="coerce").fillna(21).astype(int).values
    return df.drop(columns=["label", "difficulty_level"])


def load_nslkdd(root: str | Path, strict_counts: bool = True) -> RawData:
    root = Path(root)
    tr = _read_nsl_file(root / "KDDTrain+.txt")
    te = _read_nsl_file(root / "KDDTest+.txt")
    if strict_counts:
        assert len(tr) == 125973, f"KDDTrain+ rows {len(tr)} != 125973"
        assert len(te) == 22544, f"KDDTest+ rows {len(te)} != 22544"
    notes = ["KDDTest+ contains attack subtypes that do not occur in KDDTrain+ (known NSL-KDD property)."]
    meta = {"train_subtypes": sorted(set(tr["__subtype__"]))}
    return RawData("nslkdd", tr, te, list(NSL_CAT), list(NSL_CLASSES), False, notes, meta=meta)


def load_unswnb15(root: str | Path, strict_counts: bool = True) -> RawData:
    root = Path(root)

    def rd(fn: str) -> pd.DataFrame:
        df = pd.read_csv(root / fn, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        y = df["attack_cat"].astype(str).str.strip().replace({"Backdoors": "Backdoor", "nan": "Normal", "": "Normal"})
        df = df.drop(columns=[c for c in ["id", "label", "attack_cat"] if c in df.columns])
        df["__y__"] = y.values
        for c in UNSW_CAT:
            df[c] = df[c].astype(str).str.strip()
        return df

    tr = rd("UNSW_NB15_training-set.csv")
    te = rd("UNSW_NB15_testing-set.csv")
    if len(tr) == 82332 and len(te) == 175341:
        # Several public copies carry the two partition files under swapped names. The dataset paper (Moustafa & Slay)
        # defines the training partition as 175,341 records and the testing partition as 82,332; follow the paper.
        log.warning("UNSW-NB15 partition files are swapped (training-set.csv has 82,332 rows); swapping to the "
                    "paper's convention: train 175,341 / test 82,332")
        tr, te = te, tr
    if strict_counts:
        assert len(tr) == 175341, f"UNSW train rows {len(tr)} != 175341"
        assert len(te) == 82332, f"UNSW test rows {len(te)} != 82332"
    bad = set(tr["__y__"]) | set(te["__y__"])
    bad -= set(UNSW_CLASSES)
    if bad:
        raise ValueError(f"Unexpected UNSW-NB15 classes: {sorted(bad)}")
    log.info("UNSW-NB15 raw feature count (without id/label/attack_cat): %d", tr.shape[1] - 1)
    return RawData("unswnb15", tr, te, list(UNSW_CAT), list(UNSW_CLASSES), False, [])


# --------------------------------------------------------------------------------------------------------------
# CIC-IDS2017 (revision round 2: third, independent dataset). Accepts the common public versions:
#   * original MachineLearningCVE/*.csv (Sharafaldin et al. 2018; column " Label", no IP/protocol columns),
#   * GeneratedLabelledFlows/TrafficLabelling *.csv (with Flow ID, IPs, ports, Protocol, Timestamp),
#   * the corrected re-extraction of Engelen et al. 2021 (labels "... - Attempted" are dropped, see below),
#   * single-file Kaggle derivatives (e.g. a cleaned CSV with an "Attack Type" column) and parquet versions.
# Column names are matched after normalisation (lower case, alphanumerics only), so " Flow Duration", "Flow Duration"
# and "flow_duration" are the same column.
# --------------------------------------------------------------------------------------------------------------
CIC_DEFAULTS = {"grouping": "family", "min_class": 500, "cap_benign": 150_000, "cap_attack": 50_000,
                "test_size": 0.30, "split_seed": 0}
_CIC_ID = {"flowid", "sourceip", "srcip", "destinationip", "dstip", "timestamp", "simillarhttp", "similarhttp",
           "unnamed0", "id", "attemptedcategory", "sourceport", "srcport", "label", "attacktype", "labelcategory"}
_CIC_LABEL = ["label", "attacktype", "labelcategory"]


def _norm(c: str) -> str:
    return "".join(ch for ch in str(c).lower() if ch.isalnum())


def cic_family(lab: str) -> str | None:
    """Map a CIC-IDS2017 label of any public version to its attack family. None = drop the record (Engelen et al.'s
    'Attempted' flows: attack attempts with no malicious payload, which the corrected version labels separately)."""
    s = str(lab).strip().lower()
    if "attempt" in s or s in ("", "nan", "none"):     # empty trailing rows of some original CSV files
        return None
    rules = [("benign", "BENIGN"), ("normal", "BENIGN"), ("infiltration", "Infiltration"), ("heartbleed", "Heartbleed"),
             ("ddos", "DDoS"), ("dos", "DoS"), ("web", "WebAttack"), ("xss", "WebAttack"), ("sql", "WebAttack"),
             ("patator", "BruteForce"), ("brute", "BruteForce"), ("portscan", "PortScan"), ("port scan", "PortScan"),
             ("bot", "Bot")]
    for key, fam in rules:
        if key in s:
            return fam
    raise ValueError(f"unknown CIC-IDS2017 label {lab!r}")


def _cic_files(root: Path) -> list[Path]:
    """The files of ONE version: data/cicids2017/src/ (made by scripts/link_kaggle_data.py) if present, else the folder."""
    ok = lambda p: p.is_file() and p.suffix.lower() in (".csv", ".parquet")
    src = root / "src"
    if src.exists() and any(ok(p) for p in src.iterdir()):
        return sorted(set(p.resolve() for p in src.iterdir() if ok(p)))
    fs = [p for p in root.rglob("*") if ok(p) and "_cache" not in p.parts and "extracted" not in p.parts]
    return sorted(set(p.resolve() for p in fs))


def cic_available(root: str | Path) -> bool:
    root = Path(root)
    return root.exists() and len(_cic_files(root)) > 0


def _read_cic_file(f: Path) -> pd.DataFrame:
    if f.suffix.lower() == ".parquet":
        d = pd.read_parquet(f)
    else:
        d = pd.read_csv(f, encoding="latin1", low_memory=False, skipinitialspace=True)
    d.columns = [str(c).strip() for c in d.columns]
    # 'Fwd Header Length' appears twice in the original CSVs (pandas renames the copy to 'Fwd Header Length.1')
    d = d.drop(columns=[c for c in d.columns if c.endswith(".1") and c[:-2] in d.columns])
    d = d.loc[:, ~pd.Index([_norm(c) for c in d.columns]).duplicated()]
    return d


def _cic_clean(files: list[Path], p: dict) -> tuple[pd.DataFrame, list[str], dict]:
    frames = []
    for f in files:
        d = _read_cic_file(f)
        if not any(_norm(c) in _CIC_LABEL for c in d.columns):
            log.warning("CIC-IDS2017: %s has no label column - skipped", f.name)
            continue
        frames.append(d.rename(columns={c: _norm(c) for c in d.columns}))
    if not frames:
        raise FileNotFoundError("no CIC-IDS2017 file with a label column")
    df = pd.concat(frames, ignore_index=True, sort=False)
    del frames
    lab_col = next(c for c in _CIC_LABEL if c in df.columns)
    raw_lab = (df[lab_col].astype(str).str.strip().str.replace("�", "-", regex=False)
               .str.replace("\x96", "-", regex=False).str.replace(r"\s+-\s+", " - ", regex=True))
    info = {"files": [f.name for f in files], "n_raw": int(len(df)), "raw_labels": raw_lab.value_counts().to_dict()}
    y = raw_lab.map(cic_family) if p["grouping"] == "family" else raw_lab.where(~raw_lab.str.lower().str.contains("attempt"))
    # meta columns for the cross-dataset schema (never used as features)
    meta = pd.DataFrame(index=df.index)
    if "destinationport" in df.columns or "dstport" in df.columns:
        meta["__dport__"] = pd.to_numeric(df.get("destinationport", df.get("dstport")), errors="coerce")
    if "protocol" in df.columns:
        meta["__proto__"] = pd.to_numeric(df["protocol"], errors="coerce")
    ips = [("sourceip", "destinationip"), ("srcip", "dstip")]
    for a, b in ips:
        if a in df.columns and b in df.columns:
            sp_ = df.get("sourceport", df.get("srcport"))
            dp_ = df.get("destinationport", df.get("dstport"))
            same = (df[a].astype(str) == df[b].astype(str))
            if sp_ is not None and dp_ is not None:
                same &= (pd.to_numeric(sp_, errors="coerce") == pd.to_numeric(dp_, errors="coerce"))
            meta["__same__"] = same.astype(float)
            break
    feats = [c for c in df.columns if c not in _CIC_ID]
    X = df[feats].apply(pd.to_numeric, errors="coerce").astype(np.float32)
    del df
    X = X.replace([np.inf, -np.inf], np.nan)
    ok = X.notna().all(1).to_numpy() & y.notna().to_numpy()
    info["n_dropped_nan_inf_or_attempted"] = int((~ok).sum())
    X, y, meta = X[ok], y[ok], meta[ok]
    dup = pd.concat([X, y.rename("__y__")], axis=1).duplicated().to_numpy()
    info["n_dropped_duplicates"] = int(dup.sum())
    X, y, meta = X[~dup], y[~dup], meta[~dup]
    const = [c for c in X.columns if X[c].nunique() <= 1]
    X = X.drop(columns=const)
    out = pd.concat([X, meta], axis=1)
    out["__y__"] = y.astype(str).values
    info["dropped_constant_columns"] = const
    return out.reset_index(drop=True), list(X.columns), info


def load_cicids2017(root: str | Path, **kw) -> RawData:
    """CIC-IDS2017 (any public version, see above). No official split: ONE fixed stratified 70/30 split (seed 0),
    after cleaning (inf/NaN rows and exact duplicates dropped, constant columns dropped), attack-family grouping,
    dropping families with < min_class records and a seeded cap per class (benign and attack caps differ, so benign
    traffic stays the majority class). The cleaned table is cached under <root>/_cache (atomic write)."""
    p = {**CIC_DEFAULTS, **kw}
    root = Path(root)
    files = _cic_files(root)
    if not files:
        raise FileNotFoundError(f"No CSV/parquet files under {root}")
    import hashlib
    import pickle
    sig = hashlib.sha1(repr(([(f.name, f.stat().st_size) for f in files], sorted(p.items()), "v2")).encode()).hexdigest()[:12]
    cpath = root / "_cache" / f"clean_{sig}.pkl"
    if cpath.exists():
        with open(cpath, "rb") as fh:
            df, feats, info = pickle.load(fh)
    else:
        log.info("CIC-IDS2017: cleaning %d files (one time, cached in %s)", len(files), cpath)
        df, feats, info = _cic_clean(files, p)
        vc = df["__y__"].value_counts()
        keep = vc[vc >= p["min_class"]].index.tolist()
        info["dropped_small_classes"] = {k: int(v) for k, v in vc.items() if k not in keep}
        df = df[df["__y__"].isin(keep)]
        rng = np.random.RandomState(p["split_seed"])
        parts = []
        for k, g in df.groupby("__y__"):
            cap = p["cap_benign"] if k == "BENIGN" else p["cap_attack"]
            if len(g) > cap:
                g = g.iloc[np.sort(rng.permutation(len(g))[:cap])]
            parts.append(g)
        df = pd.concat(parts).reset_index(drop=True)
        info["class_counts_after_cap"] = df["__y__"].value_counts().to_dict()
        cpath.parent.mkdir(parents=True, exist_ok=True)
        tmp = cpath.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump((df, feats, info), fh, protocol=4)
        tmp.replace(cpath)
    tr, te = train_test_split(df, test_size=p["test_size"], stratify=df["__y__"], random_state=p["split_seed"])
    classes = sorted(df["__y__"].unique(), key=lambda c: (c != "BENIGN", c))
    log.info("CIC-IDS2017 class table after cleaning:\n%s", df["__y__"].value_counts().to_string())
    notes = [f"files: {info['files']}", f"dropped constant columns: {info['dropped_constant_columns']}",
             f"dropped families with < {p['min_class']} records: {info.get('dropped_small_classes')}",
             f"caps: benign {p['cap_benign']}, attack {p['cap_attack']}; fixed stratified {1 - p['test_size']:.0%}/"
             f"{p['test_size']:.0%} split (seed {p['split_seed']})"]
    meta = {"info": info, "has_proto": "__proto__" in df.columns, "has_dport": "__dport__" in df.columns,
            "has_same": "__same__" in df.columns, "features": feats}
    return RawData("cicids2017", tr.reset_index(drop=True), te.reset_index(drop=True), [], classes, True, notes, meta=meta)


# --------------------------------------------------------------------------------------------------------------
# Cross-dataset shift: NSL-KDD <-> UNSW-NB15 on a shared, semantically matched feature subset (binary task)
# --------------------------------------------------------------------------------------------------------------
X_NUM = ["duration", "src_bytes", "dst_bytes", "same_ip_port"]
X_CAT = ["proto", "service"]
X_CLASSES = ["Normal", "Attack"]
X_SERVICES = ["http", "ftp", "ftp_data", "smtp", "dns", "ssh", "pop3", "irc", "ssl"]
_NSL_SVC = {"http": "http", "ftp": "ftp", "ftp_data": "ftp_data", "smtp": "smtp", "domain_u": "dns", "domain": "dns",
            "ssh": "ssh", "pop_3": "pop3", "irc": "irc", "http_443": "ssl"}
_UNSW_SVC = {"http": "http", "ftp": "ftp", "ftp-data": "ftp_data", "smtp": "smtp", "dns": "dns", "ssh": "ssh",
             "pop3": "pop3", "irc": "irc", "ssl": "ssl"}


def _x_proto(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip().str.lower()
    return s.where(s.isin(["tcp", "udp", "icmp"]), "other")


_CIC_PORT_SVC = {80: "http", 8080: "http", 21: "ftp", 20: "ftp_data", 25: "smtp", 53: "dns", 22: "ssh", 110: "pop3",
                 6667: "irc", 443: "ssl"}
_CIC_FWD = ["totallengthoffwdpackets", "totlenfwdpkts", "fwdpacketslengthtotal", "totallengthfwdpackets",
            "totalfwdpacketlength", "totlenfwdpackets"]
_CIC_BWD = ["totallengthofbwdpackets", "totlenbwdpkts", "bwdpacketslengthtotal", "totallengthbwdpackets",
            "totalbwdpacketlength", "totlenbwdpackets"]


def _x_frame_cic(df: pd.DataFrame) -> pd.DataFrame:
    """CIC-IDS2017 flow records -> shared schema. Flow Duration is in microseconds (NSL-KDD and UNSW-NB15: seconds);
    forward/backward payload bytes play the role of source/destination bytes; the service is derived from the
    destination port; same_ip_port needs the IP/port columns (0 when the version has none)."""
    def col(cands):
        c = next((c for c in cands if c in df.columns), None)
        if c is None:
            raise KeyError(f"CIC-IDS2017: none of the columns {cands} is present")
        return pd.to_numeric(df[c], errors="coerce").fillna(0).to_numpy(dtype=np.float64)
    out = pd.DataFrame(index=df.index)
    out["duration"] = np.log1p(np.clip(col(["flowduration"]) / 1e6, 0, None))
    out["src_bytes"] = np.log1p(np.clip(col(_CIC_FWD), 0, None))
    out["dst_bytes"] = np.log1p(np.clip(col(_CIC_BWD), 0, None))
    out["same_ip_port"] = (df["__same__"].fillna(0).to_numpy() > 0).astype(float) if "__same__" in df else 0.0
    if "__proto__" in df:
        out["proto"] = df["__proto__"].map({6: "tcp", 17: "udp", 1: "icmp"}).fillna("other").astype(str)
    if "__dport__" in df:
        out["service"] = df["__dport__"].map(_CIC_PORT_SVC).fillna("other").astype(str)
    else:
        out["service"] = "other"
    out["__y__"] = np.where(df["__y__"].astype(str) == "BENIGN", "Normal", "Attack")
    return out.reset_index(drop=True)


def _x_frame(df: pd.DataFrame, src: str) -> pd.DataFrame:
    """Map one dataset's records to the shared schema. Numeric columns get log1p (a fixed transform, nothing is fit)."""
    if src == "cicids2017":
        return _x_frame_cic(df)
    if src == "nslkdd":
        cols = {"duration": "duration", "src_bytes": "src_bytes", "dst_bytes": "dst_bytes", "same_ip_port": "land",
                "proto": "protocol_type", "service": "service"}
        svc = df[cols["service"]].astype(str).str.strip().str.lower().map(_NSL_SVC)
    else:
        cols = {"duration": "dur", "src_bytes": "sbytes", "dst_bytes": "dbytes", "same_ip_port": "is_sm_ips_ports",
                "proto": "proto", "service": "service"}
        svc = df[cols["service"]].astype(str).str.strip().str.lower().map(_UNSW_SVC)
    out = pd.DataFrame(index=df.index)
    for c in ["duration", "src_bytes", "dst_bytes"]:
        out[c] = np.log1p(np.clip(pd.to_numeric(df[cols[c]], errors="coerce").fillna(0).to_numpy(dtype=np.float64), 0, None))
    out["same_ip_port"] = (pd.to_numeric(df[cols["same_ip_port"]], errors="coerce").fillna(0) > 0).astype(float)
    out["proto"] = _x_proto(df[cols["proto"]])
    out["service"] = svc.fillna("other").astype(str)
    out["__y__"] = np.where(df["__y__"].astype(str) == "Normal", "Normal", "Attack")
    return out.reset_index(drop=True)


def load_cross(src: str, tgt: str, root: Path, strict_counts: bool = True) -> RawData:
    """Train on the official training partition of ``src``; the main test set is the official test partition of ``tgt``;
    the official test partition of ``src`` is kept as the in-domain reference (extra test 'in_domain')."""
    ld = {"nslkdd": lambda: load_nslkdd(root / "nslkdd", strict_counts),
          "unswnb15": lambda: load_unswnb15(root / "unswnb15", strict_counts),
          "cicids2017": lambda: load_cicids2017(root / "cicids2017")}
    a, b = ld[src](), ld[tgt]()
    tr, te_in, te_x = _x_frame(a.train, src), _x_frame(a.test, src), _x_frame(b.test, tgt)
    cats = list(X_CAT)
    if "proto" not in tr.columns or "proto" not in te_x.columns:     # CIC-IDS2017 version without a Protocol column
        cats = [c for c in cats if c != "proto"]
        tr, te_in, te_x = (d.drop(columns=["proto"], errors="ignore") for d in (tr, te_in, te_x))
    notes = [f"cross-dataset {src}->{tgt}: shared features {X_NUM + cats}, binary Normal/Attack, log1p on durations "
             f"and byte counts, min-max and one-hot fitted on the {src} training part only"]
    cat_categories = {"proto": ["icmp", "other", "tcp", "udp"], "service": sorted(X_SERVICES + ["other"])}
    return RawData(f"x_{src}2{tgt}", tr, te_x, cats, list(X_CLASSES), False, notes,
                   extra_tests={"in_domain": te_in}, cat_categories={k: cat_categories[k] for k in cats})


DATASETS = ["nslkdd", "unswnb15", "cicids2017"]


def parse_cross(name: str) -> tuple[str, str] | None:
    """'x_<src>2<tgt>' -> (src, tgt); dataset names contain digits, so match against the known names."""
    if not name.startswith("x_"):
        return None
    rest = name[2:]
    for s in DATASETS:
        if rest.startswith(s + "2") and rest[len(s) + 1:] in DATASETS and rest[len(s) + 1:] != s:
            return s, rest[len(s) + 1:]
    return None


def available(name: str, root: str | Path = "data") -> bool:
    """True if the raw files a dataset needs are present (no loading)."""
    root = Path(root)
    if name in ("toy", "x_toy"):
        return True
    if name == "nslkdd":
        return (root / "nslkdd" / "KDDTrain+.txt").exists() and (root / "nslkdd" / "KDDTest+.txt").exists()
    if name == "unswnb15":
        return all((root / "unswnb15" / f).exists() for f in ("UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv"))
    if name == "cicids2017":
        return cic_available(root / "cicids2017")
    xt = parse_cross(name)
    return bool(xt) and available(xt[0], root) and available(xt[1], root)


def all_dataset_names() -> list[str]:
    return DATASETS + ["toy", "x_toy"] + [f"x_{a}2{b}" for a in DATASETS for b in DATASETS if a != b]


def load_toy(n_train: int = 12000, n_test: int = 4000) -> RawData:
    """Synthetic imbalanced tabular data used ONLY for smoke tests and unit tests (no real-data claims)."""
    rng = np.random.RandomState(0)
    shares = np.array([0.50, 0.25, 0.15, 0.07, 0.02, 0.01])
    names = ["Normal", "DoS", "Probe", "R2L", "U2R", "Rare"]
    d_num, centers = 10, rng.randn(6, 10) * 1.2

    def gen(n: int, shift: float) -> pd.DataFrame:
        y = rng.choice(6, size=n, p=shares)
        x = centers[y] + rng.randn(n, d_num) * (1.0 + 0.2 * (y % 3))[:, None] + shift
        x[:, 0] = np.abs(x[:, 0]) ** 1.5
        df = pd.DataFrame(x, columns=[f"f{i}" for i in range(d_num)])
        df["proto"] = np.where(rng.rand(n) < 0.7, np.array(["tcp", "udp", "icmp"])[y % 3], "tcp")
        df["svc"] = np.where(rng.rand(n) < 0.6, np.array(["http", "ftp", "dns", "ssh"])[y % 4], "other")
        df["__y__"] = np.array(names)[y]
        return df

    return RawData("toy", gen(n_train, 0.0), gen(n_test, 0.15), ["proto", "svc"], names, False, ["synthetic toy data"])


@lru_cache(maxsize=4)
def load_raw(name: str, root: str, strict_counts: bool = True) -> RawData:
    if name == "toy":
        return load_toy()
    if name == "nslkdd":
        return load_nslkdd(Path(root) / "nslkdd", strict_counts)
    if name == "unswnb15":
        return load_unswnb15(Path(root) / "unswnb15", strict_counts)
    if name == "cicids2017":
        return load_cicids2017(Path(root) / "cicids2017")
    xt = parse_cross(name)
    if xt:
        return load_cross(xt[0], xt[1], Path(root), strict_counts)
    if name == "x_toy":   # tests only: toy data with a binary label and an extra test set
        t = load_toy()
        f = lambda d: d.assign(__y__=np.where(d["__y__"] == "Normal", "Normal", "Attack"))
        return RawData("x_toy", f(t.train), f(t.test), t.cat_cols, list(X_CLASSES), False, [], {"in_domain": f(t.test)})
    raise ValueError(f"unknown dataset {name}")


@dataclass
class Split:
    name: str
    seed: int
    X_tr: np.ndarray
    y_tr: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_te: np.ndarray
    y_te: np.ndarray
    class_names: list[str]
    feature_names: list[str]
    rare_ids: list[int]
    raw_feature_dim: int
    te_meta: dict = field(default_factory=dict)      # per-test-record meta arrays (NSL-KDD: subtype, difficulty)
    extra: dict = field(default_factory=dict)        # name -> (X, y) further test sets (cross-dataset: in-domain test)
    raw_tr: pd.DataFrame | None = None               # TRAIN-part raw rows (features + __y__), for table generators
    transform: object = None                         # callable(raw DataFrame) -> X, the fitted train-only pipeline
    raw_meta: dict = field(default_factory=dict)
    cat_groups: list = field(default_factory=list)   # index arrays of the one-hot block of each categorical column
    label_info: dict = field(default_factory=dict)   # set by label_subset(): labelled fraction and counts

    @property
    def K(self) -> int:
        return len(self.class_names)

    @property
    def dim(self) -> int:
        return self.X_tr.shape[1]

    def counts(self, part: str = "tr") -> np.ndarray:
        return np.bincount(getattr(self, "y_" + part), minlength=self.K)


def _split_idx(y: np.ndarray, val_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Stratified split; classes with < 2 samples go entirely to train."""
    cnt = np.bincount(y)
    tiny = np.where(cnt[y] < 2)[0]
    rest = np.where(cnt[y] >= 2)[0]
    tr, va = train_test_split(rest, test_size=val_frac, stratify=y[rest], random_state=seed)
    return np.sort(np.concatenate([tr, tiny])), np.sort(va)


def prepare(name: str, data_root: str = "data", seed: int = 42, val_frac: float = 0.2, rare_thresh: float = 0.015,
            strict_counts: bool = True) -> Split:
    raw = load_raw(name, str(data_root), strict_counts)
    cidx = {c: i for i, c in enumerate(raw.class_names)}
    y_all = raw.train["__y__"].map(cidx).to_numpy()
    y_te = raw.test["__y__"].map(cidx).to_numpy()
    if np.isnan(y_all.astype(float)).any() or np.isnan(y_te.astype(float)).any():
        raise ValueError("labels outside class list")
    y_all, y_te = y_all.astype(np.int64), y_te.astype(np.int64)
    feats = [c for c in raw.train.columns if not c.startswith("__")]
    cat = [c for c in raw.cat_cols if c in feats]
    num = [c for c in feats if c not in cat]
    itr, iva = _split_idx(y_all, val_frac, seed)
    dtr, dva, dte = raw.train.iloc[itr], raw.train.iloc[iva], raw.test

    # ---- numeric: optional log1p (columns chosen on TRAIN), then min-max fit on TRAIN
    ntr = dtr[num].to_numpy(dtype=np.float64)
    lcols = np.where((ntr.min(0) >= 0) & (ntr.max(0) > 1e3))[0] if raw.log1p else np.array([], dtype=int)
    if len(lcols):
        ntr[:, lcols] = np.log1p(np.clip(ntr[:, lcols], 0, None))
    sc = MinMaxScaler().fit(ntr)
    cats = [raw.cat_categories[c] for c in cat] if cat and all(c in raw.cat_categories for c in cat) else "auto"
    enc = OneHotEncoder(categories=cats, handle_unknown="ignore", sparse_output=False).fit(dtr[cat].astype(str)) if cat else None

    def transform(d: pd.DataFrame) -> np.ndarray:
        """The train-only pipeline (log1p columns, min-max, one-hot) applied to any raw frame; output clipped to [0, 1]."""
        a = d[num].to_numpy(dtype=np.float64).copy()
        if len(lcols):
            a[:, lcols] = np.log1p(np.clip(a[:, lcols], 0, None))
        parts = [np.clip(sc.transform(a), 0.0, 1.0)]
        if enc is not None:
            parts.append(enc.transform(d[cat].astype(str)))
        return np.hstack(parts).astype(np.float32)

    names = list(num) + (list(enc.get_feature_names_out(cat)) if enc is not None else [])
    groups, off = [], len(num)
    for cats_k in (enc.categories_ if enc is not None else []):
        groups.append(np.arange(off, off + len(cats_k)))
        off += len(cats_k)
    X_tr, X_va, X_te = transform(dtr), transform(dva), transform(dte)
    y_tr, y_va = y_all[itr], y_all[iva]
    share = np.bincount(y_tr, minlength=len(raw.class_names)) / len(y_tr)
    rare = [int(i) for i in np.where(share < rare_thresh)[0]]
    te_meta = {c[2:-2]: raw.test[c].to_numpy() for c in raw.test.columns if c.startswith("__") and c != "__y__"}
    extra = {}
    for k, d in raw.extra_tests.items():
        extra[k] = (transform(d), d["__y__"].map(cidx).to_numpy().astype(np.int64))
    raw_tr = dtr[feats + ["__y__"]].reset_index(drop=True)
    return Split(name, seed, X_tr, y_tr, X_va, y_va, X_te, y_te, list(raw.class_names), names, rare, len(feats),
                 te_meta, extra, raw_tr, transform, dict(raw.meta), groups)


def dataset_report(sp: Split, out_csv: str | Path | None = None) -> pd.DataFrame:
    tr, va, te = sp.counts("tr"), sp.counts("val"), sp.counts("te")
    df = pd.DataFrame({"class": sp.class_names, "train": tr, "val": va, "test": te,
                       "train_share": tr / tr.sum(), "rare": [i in sp.rare_ids for i in range(sp.K)]})
    df["dataset"], df["feature_dim"], df["raw_features"] = sp.name, sp.dim, sp.raw_feature_dim
    log.info("\n%s", df.to_string(index=False))
    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
    return df


def label_subset(sp: Split, fraction: float, min_per_class: int = 5, seed: int = 0) -> Split:
    """Label-scarce protocol: keep the labels of a stratified ``fraction`` of the TRAIN and of the VALIDATION part
    (at least ``min_per_class`` records per class, or all records of a smaller class). The returned split holds only
    the labelled records; the caller keeps the full split for label-free pretraining. Test data are untouched."""
    from dataclasses import replace
    rng = np.random.RandomState(10_000 + seed)

    def pick(y):
        idx = []
        for k in np.unique(y):
            w = np.where(y == k)[0]
            n = int(min(len(w), max(min_per_class, round(fraction * len(w)))))
            idx.append(rng.choice(w, size=n, replace=False))
        return np.sort(np.concatenate(idx))

    itr, iva = pick(sp.y_tr), pick(sp.y_val)
    info = {"fraction": fraction, "min_per_class": min_per_class, "n_train_labelled": int(len(itr)),
            "n_val_labelled": int(len(iva)), "n_train_total": int(len(sp.y_tr)),
            "train_counts": {sp.class_names[k]: int(c) for k, c in zip(*np.unique(sp.y_tr[itr], return_counts=True))}}
    raw = sp.raw_tr.iloc[itr].reset_index(drop=True) if sp.raw_tr is not None else None
    return replace(sp, X_tr=sp.X_tr[itr], y_tr=sp.y_tr[itr], X_val=sp.X_val[iva], y_val=sp.y_val[iva], raw_tr=raw,
                   label_info=info)
