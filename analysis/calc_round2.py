"""Revision-round-2 analysis: implements the tests of PREREG.md (H1-H8) on every result available so far.

    python analysis/calc_round2.py [--archive results_archive] [--runs runs/round2_4090] [--out runs/round2_4090/analysis]

Sources (later = higher priority when the same (dataset, seed, variant) exists twice):
  round1   results_archive/commit1,3,4  - the manuscript's ten-seed core runs (fast budget, Kaggle T4)
  kaggleA  results_archive/round2_kaggle_A - C2-CTGAN, NSL-KDD shift subsets (fast budget, Kaggle T4)
  kaggleB  results_archive/round2_kaggle_B - cross-dataset NSL-KDD <-> UNSW-NB15 (fast budget, Kaggle T4)
  r2_4090  <runs>/results/raw          - plans/round2_4090.yaml (E1-E8)
Paired comparisons use the seeds both methods have IN THE SAME SOURCE when that source has >= 5 common seeds
(same hardware and session); otherwise records are combined across sources (latest wins) and the pair is flagged
"mixed". Means in the overview tables use latest-wins records. The script runs on partial results: families
without data are listed as missing. Outputs: numbers_round2.json, report_round2.md, all_runs.csv.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repository root
from gcids.stats import holm, paired_test                       # noqa: E402

MARGIN = 0.02            # TOST equivalence margin (Macro-F1), PREREG
ALPHA = 0.05
FRACS = ["0.01", "0.05", "0.2"]
LF = ["C1", "C1b-noise", "SCARF", "G-DDPM-edit", "G-VAE-recon"]
LA = ["SupCon", "C3-realpair", "C2-GAN"]
CORE = ["S0", "C1", "C1b-noise", "SupCon", "C3-realpair", "SCARF", "C2-VAE", "C2-GAN", "GC-mask-GAN"]
MAIN_DS = ["nslkdd", "unswnb15", "cicids2017"]
METRICS = ["macro_f1", "rare_f1", "rare_recall", "macro_pr_auc", "g_mean", "mcc", "balanced_accuracy"]


# ------------------------------------------------------------------------------------------------ loading
def _read(p: Path):
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue      # a line cut by a kill: the run is redone by the queue


def sources(archive: Path, runs: Path) -> list[tuple[str, list[Path]]]:
    c = archive
    r1 = [c / "commit1/raw/nslkdd_s0.jsonl", c / "commit1/raw/nslkdd_s1.jsonl", c / "commit3/raw/unswnb15_s0.jsonl",
          c / "commit3/raw/unswnb15_s1.jsonl", c / "commit4/raw/ext_nsl_a.jsonl", c / "commit4/raw/ext_nsl_b.jsonl",
          c / "commit4/raw/ext_unsw_a.jsonl", c / "commit4/raw/ext_unsw_b.jsonl"]
    out = [("round1", [p for p in r1 if p.exists()])]
    for name, d in (("kaggleA", c / "round2_kaggle_A/results/raw"), ("kaggleB", c / "round2_kaggle_B/results/raw"),
                    ("r2_4090", runs / "results/raw")):
        out.append((name, sorted(d.glob("*.jsonl")) if d.exists() else []))
    return out


def flatten(r: dict, src: str) -> dict:
    v = r["variant"]
    base, _, mod = v.partition("@")
    row = {"source": src, "dataset": r["dataset"], "seed": int(r["seed"]), "variant": v, "base": base,
           "mod": ("@" + mod) if mod else "", "method": r.get("method"), "gpu": (r.get("hw") or {}).get("gpu"),
           "wall_seconds": r.get("wall_seconds", np.nan)}
    m = (r.get("metrics") or {}).get("mlp")
    if m:
        for k in METRICS:
            row[k] = m.get(k, np.nan)
    row["val_f1"] = (r.get("val_f1") or {}).get("mlp", np.nan)
    row["silhouette"] = (r.get("embedding") or {}).get("silhouette", np.nan)
    sh = r.get("shift") or {}
    row["unseen_dr"] = (sh.get("unseen") or {}).get("detection_rate", np.nan)
    row["seen_dr"] = (sh.get("seen") or {}).get("detection_rate", np.nan)
    row["kdd21_macro_f1"] = (sh.get("kddtest21") or {}).get("macro_f1", np.nan)
    row["indomain_macro_f1"] = ((r.get("extra_tests") or {}).get("in_domain") or {}).get("macro_f1", np.nan)
    row["indomain_rare_f1"] = ((r.get("extra_tests") or {}).get("in_domain") or {}).get("rare_f1", np.nan)
    g = (r.get("genq") or {}).get("overall")
    if g:
        for k in ("mmd2", "wasserstein", "precision", "recall", "density", "coverage", "c2st_auc", "memorisation"):
            row["gq_" + k] = g.get(k, np.nan)
    cost = r.get("cost") or {}
    row["gen_train_seconds"] = (cost.get("generator_train") or {}).get("seconds", np.nan) if isinstance(cost.get("generator_train"), dict) else np.nan
    row["labels_n"] = (r.get("labels") or {}).get("n_train_labelled", np.nan)
    return row


def load_all(archive: Path, runs: Path) -> pd.DataFrame:
    rows, order = [], {}
    for i, (src, files) in enumerate(sources(archive, runs)):
        order[src] = i
        recs = {}
        for f in files:
            for r in _read(f):
                if "dataset" in r and "variant" in r:
                    recs[(r["dataset"], r["seed"], r["variant"])] = r       # last record wins within a source
        rows += [flatten(r, src) for r in recs.values()]
    df = pd.DataFrame(rows)
    if len(df):
        df["prio"] = df.source.map(order)
    return df


def latest(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values("prio").drop_duplicates(["dataset", "seed", "variant"], keep="last")


# ------------------------------------------------------------------------------------------------ statistics
def tost(d: np.ndarray, margin: float = MARGIN) -> float:
    d = np.asarray(d, float)
    if len(d) < 2:
        return np.nan
    if d.std(ddof=1) == 0:
        return 0.0 if abs(d.mean()) < margin else 1.0
    p_lo = sps.ttest_1samp(d, -margin, alternative="greater").pvalue
    p_hi = sps.ttest_1samp(d, margin, alternative="less").pvalue
    return float(max(p_lo, p_hi))


def pair(df: pd.DataFrame, ds: str, A: str, B: str, metric: str = "macro_f1", min_same: int = 5) -> dict | None:
    d = df[(df.dataset == ds) & df[metric].notna()] if metric in df else df.iloc[0:0]
    a_all, b_all = d[d.variant == A], d[d.variant == B]
    if a_all.empty or b_all.empty:
        return None
    best = None
    for src in sorted(set(a_all.source) & set(b_all.source), key=lambda s: -a_all[a_all.source == s].prio.iloc[0]):
        sa = a_all[a_all.source == src].set_index("seed")[metric]
        sb = b_all[b_all.source == src].set_index("seed")[metric]
        common = sorted(set(sa.index) & set(sb.index))
        if best is None or len(common) > len(best[1]):
            best = (src, common, sa, sb)
    if best is not None and len(best[1]) >= min_same:
        src, seeds, sa, sb = best
        a, b, how = sa.loc[seeds].to_numpy(), sb.loc[seeds].to_numpy(), src
    else:
        la, lb = latest(a_all).set_index("seed"), latest(b_all).set_index("seed")
        seeds = sorted(set(la.index) & set(lb.index))
        if len(seeds) < 2:
            return None
        a, b = la.loc[seeds, metric].to_numpy(), lb.loc[seeds, metric].to_numpy()
        srcs = sorted(set(la.loc[seeds, "source"]) | set(lb.loc[seeds, "source"]))
        how = srcs[0] if len(srcs) == 1 else "mixed:" + "+".join(srcs)
    t = paired_test(a, b)
    lo, hi = t.pop("ci_boot")
    t.pop("ci_t", None)
    return {"dataset": ds, "A": A, "B": B, "metric": metric, **t, "ci_lo": lo, "ci_hi": hi,
            "tost_p": tost(a - b), "seeds": [int(s) for s in seeds], "pair_source": how}


def family(df: pd.DataFrame, ds: str, pairs: list[tuple[str, str]], metric: str = "macro_f1") -> list[dict]:
    rows = [r for r in (pair(df, ds, A, B, metric) for A, B in pairs) if r]
    for key in ("t_p", "wilcoxon_p"):
        for r, v in zip(rows, holm([r[key] for r in rows])):
            r[key + "_holm"] = v
    for r in rows:
        r["verdict"] = verdict(r)
    return rows


def verdict(r: dict) -> str:
    sig = r.get("t_p_holm", 1) < ALPHA and r.get("wilcoxon_p_holm", 1) < ALPHA
    if sig:
        return "A > B" if r["mean_diff"] > 0 else "A < B"
    if r.get("tost_p", 1) < ALPHA:
        return f"equivalent (±{MARGIN})"
    if r.get("t_p", 1) < ALPHA:
        return "trend (unadjusted p<0.05 only)"
    return "no detectable difference"


# ------------------------------------------------------------------------------------------------ hypotheses
def h1(df, gq):
    out = {}
    for ds in MAIN_DS:
        fam = family(df, ds, [(T, C) for T in ("C2-CTGAN", "C2-DDPM") for C in ("C2-GAN", "C3-realpair", "C1b-noise")])
        fid = {}
        for v in ("GenQ-VAE", "GenQ-GAN", "GenQ-CTGAN", "GenQ-DDPM"):
            g = gq[(gq.dataset == ds) & (gq.variant == v)]
            if len(g):
                fid[v] = {k[3:]: [float(g[k].mean()), float(g[k].std(ddof=1)) if len(g) > 1 else None, int(g[k].notna().sum())]
                          for k in g.columns if k.startswith("gq_") and g[k].notna().any()}
        if fam or fid:
            withdraw = any(r["B"] == "C3-realpair" and r["verdict"] == "A > B" for r in fam)
            # PREREG rule is mechanical; record whether the better generator is also the higher-fidelity one (MMD^2)
            mmd = {v[5:]: x["mmd2"][0] for v, x in fid.items() if "mmd2" in x}
            out[ds] = {"family": fam, "fidelity": fid, "fidelity_claim_withdrawn": withdraw,
                       "lower_mmd2_than_cGAN": {k: bool(v < mmd["GAN"]) for k, v in mmd.items() if k != "GAN" and "GAN" in mmd}}
    return out


def h2(df):
    out = {}
    for ds in MAIN_DS:
        for f in FRACS:
            s = f"@lab{f}"
            fam = family(df, ds, [(T + s, "C3-realpair" + s) for T in ("C2-GAN", "C2-DDPM", "C2-CTGAN")])
            if fam:
                out[f"{ds}{s}"] = {"family": fam, "positive": [r["A"] for r in fam if r["verdict"] == "A > B"]}
    return out


def h3(df):
    out = {}
    for ds in MAIN_DS:
        for s in [""] + [f"@lab{f}" for f in FRACS]:
            fam = family(df, ds, [(G + s, C + s) for G in ("G-DDPM-edit", "G-VAE-recon") for C in ("C1", "C1b-noise", "SCARF")])
            if fam:
                out[f"{ds}{s or '@lab1'}"] = {"family": fam, "positive": [f"{r['A']} > {r['B']}" for r in fam if r["verdict"] == "A > B"]}
    return out


def h4(df):
    out, L = {}, latest(df)
    for ds in MAIN_DS:
        for s in [""] + [f"@lab{f}" for f in FRACS]:
            cand = L[(L.dataset == ds) & L.variant.isin([m + s for m in LF])].groupby("variant").val_f1.mean().dropna()
            if cand.empty:
                continue
            best = cand.idxmax()
            fam = family(df, ds, [(best, "S0" + s), (best, "LightGBM" + s)])
            if fam:
                out[f"{ds}{s or '@lab1'}"] = {"best_label_free_by_val": best, "val_f1": cand.round(4).to_dict(), "family": fam}
    return out


def h5(df):
    out = {}
    L = latest(df)
    for s in ["", "@full"] + [f"@lab{f}" for f in FRACS]:
        d = L[(L.dataset == "nslkdd") & L.unseen_dr.notna() & L.variant.isin([m + s for m in LA + LF])].copy()
        if d.empty:
            continue
        d["gap"] = d.unseen_dr - d.seen_dr
        per = {}
        for v, g in d.groupby("variant"):
            per[v] = {"unseen_dr": float(g.unseen_dr.mean()), "seen_dr": float(g.seen_dr.mean()), "gap": float(g.gap.mean()),
                      "gap_sd": float(g.gap.std(ddof=1)) if len(g) > 1 else None, "n": int(len(g)),
                      "kdd21_macro_f1": float(g.kdd21_macro_f1.mean())}
        d["grp"] = np.where(d.base.isin(LA), "label_aware", "label_free")
        w = d.groupby(["seed", "grp"]).gap.mean().unstack()
        res = {"per_method": per}
        if {"label_aware", "label_free"} <= set(w.columns):
            w = w.dropna()
            if len(w) >= 2:
                t = paired_test(w.label_aware.to_numpy(), w.label_free.to_numpy())
                lo, hi = t.pop("ci_boot"); t.pop("ci_t", None)
                res["label_aware_minus_label_free_gap"] = {**t, "ci_lo": lo, "ci_hi": hi,
                                                           "supports_H5": bool(t["mean_diff"] < 0 and t["t_p"] < ALPHA)}
        out[s or "@lab1"] = res
    return out


def h6(df):
    out = {}
    L = latest(df)
    for ds in sorted(x for x in df.dataset.unique() if str(x).startswith("x_")):
        d = L[(L.dataset == ds) & L.indomain_macro_f1.notna()]
        if d.empty:
            continue
        per, drops = {}, []
        for v, g in d.groupby("variant"):
            t = paired_test(g.macro_f1.to_numpy(), g.indomain_macro_f1.to_numpy())
            lo, hi = t.pop("ci_boot"); t.pop("ci_t", None)
            per[v] = {"target": t["mean_a"], "in_domain": t["mean_b"], "drop": t["mean_diff"], "ci_lo": lo, "ci_hi": hi,
                      "t_p": t["t_p"], "wilcoxon_p": t["wilcoxon_p"], "n": t["n"],
                      "target_sd": float(g.macro_f1.std(ddof=1)) if len(g) > 1 else None}
            drops.append(t["t_p"])
        for (v, r), ph in zip(per.items(), holm(drops)):
            r["t_p_holm"] = ph
        tab = pd.DataFrame(per).T
        tau = sps.kendalltau(tab.in_domain.astype(float), tab.target.astype(float)) if len(tab) >= 3 else None
        fam = family(df, ds, [("C2-GAN", "C3-realpair"), ("C2-GAN", "C1b-noise"), ("C2-GAN", "LightGBM")])
        out[ds] = {"per_method": per, "family": fam, "all_degrade": bool(all(r["drop"] < 0 for r in per.values())),
                   "rank_kendall_in_domain_vs_target": (None if tau is None else {"tau": float(tau.statistic), "p": float(tau.pvalue)})}
    return out


def h7(df):
    out = {}
    for ds in MAIN_DS[:2]:
        fam_full = family(df, ds, [(m + "@full", "C2-GAN@full") for m in CORE if m != "C2-GAN"] + [("LightGBM@full", "C2-GAN@full")])
        if not fam_full:
            continue
        fam_fast = {r["A"]: r for r in family(df, ds, [(m, "C2-GAN") for m in CORE if m != "C2-GAN"] + [("LightGBM", "C2-GAN")])}
        comp = []
        for r in fam_full:
            base = r["A"].replace("@full", "")
            f = fam_fast.get(base)
            comp.append({"method": base, "diff_full": r["mean_diff"], "verdict_full": r["verdict"],
                         "diff_fast": f["mean_diff"] if f else None, "verdict_fast": f["verdict"] if f else None,
                         "same_sign": (None if f is None else bool(np.sign(r["mean_diff"]) == np.sign(f["mean_diff"])))})
        out[ds] = {"family_full": fam_full, "fast_vs_full": comp,
                   "n_same_sign": sum(1 for c in comp if c["same_sign"]), "n_compared": sum(1 for c in comp if c["same_sign"] is not None)}
    return out


def h8(df):
    L = latest(df)
    d = L[(L.dataset == "nslkdd") & L.seed.isin([42, 123, 456, 789, 1011])]
    meths = ["C1b-noise", "SupCon", "C3-realpair", "C2-GAN"]
    base = d[d.variant.isin(meths)].groupby("variant").macro_f1.mean()
    if len(base) < len(meths):
        return {}
    out = {"base_means": base.round(4).to_dict(), "settings": {}}
    for s in sorted({m for m in d["mod"].unique() if m and not m.startswith("@lab") and m != "@full"}):
        cur = d[d.variant.isin([m + s for m in meths])].groupby("base").macro_f1.mean()
        if len(cur) < len(meths):
            continue
        tau = sps.kendalltau(base.loc[meths], cur.loc[meths])
        out["settings"][s] = {"means": cur.round(4).to_dict(), "kendall_tau": float(tau.statistic), "stable": bool(tau.statistic > 0.6)}
    if out["settings"]:
        out["share_stable"] = float(np.mean([v["stable"] for v in out["settings"].values()]))
    return out


def overview(df):
    L = latest(df)
    L = L[L.macro_f1.notna()] if "macro_f1" in L else L.iloc[0:0]
    g = L.groupby(["dataset", "mod", "base"])
    t = pd.DataFrame({"macro_f1": g.macro_f1.mean(), "macro_f1_sd": g.macro_f1.std(ddof=1), "rare_f1": g.rare_f1.mean(),
                      "rare_f1_sd": g.rare_f1.std(ddof=1), "n": g.seed.nunique(), "sources": g.source.agg(lambda s: "+".join(sorted(set(s)))),
                      "wall_s": g.wall_seconds.mean()}).reset_index()
    return t


# ------------------------------------------------------------------------------------------------ report
def _f(x, d=4):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def md_family(rows: list[dict]) -> list[str]:
    out = ["| A | B | n | mean A | mean B | Δ (A−B) | 95 % CI | t p (Holm) | Wilcoxon p (Holm) | TOST p | verdict | pairs from |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['A']} | {r['B']} | {r['n']} | {_f(r['mean_a'])} | {_f(r['mean_b'])} | {r['mean_diff']:+.4f} | "
                   f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | {_f(r['t_p'], 3)} ({_f(r.get('t_p_holm'), 3)}) | "
                   f"{_f(r['wilcoxon_p'], 3)} ({_f(r.get('wilcoxon_p_holm'), 3)}) | {_f(r['tost_p'], 3)} | {r['verdict']} | {r['pair_source']} |")
    return out


def report(N: dict, ov: pd.DataFrame, cov: pd.DataFrame) -> str:
    L = ["# Round-2 analysis (PREREG.md)", "", f"Generated {pd.Timestamp.now():%Y-%m-%d %H:%M}. Metric: Macro-F1 of the MLP probe "
         f"unless stated. Holm within each family; verdict 'A > B' needs Holm p < 0.05 in BOTH the t-test and the Wilcoxon test; "
         f"'equivalent' = TOST p < 0.05 with margin ±{MARGIN}.", "", "## Coverage (records per source)", "",
         cov.to_markdown(index=False), ""]
    names = {"H1": "stronger conditional generator", "H2": "generated views with scarce labels",
             "H3": "label-free generative views vs label-free augmentations", "H4": "label-free pretraining vs supervised (scarce labels)",
             "H5": "unseen-subtype mechanism (NSL-KDD)", "H6": "cross-dataset shift", "H7": "full training budget", "H8": "hyper-parameter sensitivity"}
    for h, title in names.items():
        L += [f"## {h} – {title}", ""]
        part = N.get(h) or {}
        if not part:
            L += ["*No data yet.*", ""]
            continue
        if h == "H5":
            for s, r in part.items():
                L += [f"**{s}**", "", "| method | unseen DR | seen DR | gap | KDDTest-21 F1 | n |", "|---|---|---|---|---|---|"]
                L += [f"| {v} | {_f(x['unseen_dr'])} | {_f(x['seen_dr'])} | {x['gap']:+.4f} | {_f(x['kdd21_macro_f1'])} | {x['n']} |"
                      for v, x in r["per_method"].items()]
                g = r.get("label_aware_minus_label_free_gap")
                if g:
                    L += ["", f"label-aware minus label-free gap: {g['mean_diff']:+.4f} [{g['ci_lo']:+.4f}, {g['ci_hi']:+.4f}], "
                              f"t p = {_f(g['t_p'], 3)}, Wilcoxon p = {_f(g['wilcoxon_p'], 3)} -> H5 supported: {g['supports_H5']}"]
                L.append("")
            continue
        if h == "H8":
            L += [f"base means: {part['base_means']}", "", "| setting | Kendall τ | stable (τ > 0.6) | means |", "|---|---|---|---|"]
            L += [f"| {s} | {x['kendall_tau']:+.2f} | {x['stable']} | {x['means']} |" for s, x in part.get("settings", {}).items()]
            L += ["", f"share of stable settings: {part.get('share_stable')}", ""]
            continue
        for key, r in part.items():
            L += [f"**{key}**", ""]
            if h == "H6":
                L += ["| method | in-domain | target | drop | 95 % CI | Holm p | target SD |", "|---|---|---|---|---|---|---|"]
                L += [f"| {v} | {_f(x['in_domain'])} | {_f(x['target'])} | {x['drop']:+.4f} | [{x['ci_lo']:+.4f}, {x['ci_hi']:+.4f}] | "
                      f"{_f(x.get('t_p_holm'), 3)} | {_f(x['target_sd'])} |" for v, x in sorted(r["per_method"].items(), key=lambda kv: -kv[1]["target"])]
                L += ["", f"all methods degrade: {r['all_degrade']}; Kendall τ (in-domain vs target ranking): {r['rank_kendall_in_domain_vs_target']}", ""]
            if h == "H1" and r.get("fidelity"):
                L += ["| generator | MMD² | precision | recall | density | coverage | C2ST AUC |", "|---|---|---|---|---|---|---|"]
                for v, x in r["fidelity"].items():
                    g = lambda k: _f(x.get(k, [None])[0])
                    L.append(f"| {v} | {g('mmd2')} | {g('precision')} | {g('recall')} | {g('density')} | {g('coverage')} | {g('c2st_auc')} |")
                L += ["", f"pre-registered rule 'fidelity does not drive downstream results' withdrawn (C2-* > C3-realpair): "
                          f"{r['fidelity_claim_withdrawn']}; generator has lower MMD² than the cGAN: {r['lower_mmd2_than_cGAN']}", ""]
            if h == "H4":
                L += [f"best label-free method by validation Macro-F1: {r['best_label_free_by_val']} ({r['val_f1']})", ""]
            if h == "H7":
                L += [f"same sign as the reduced budget: {r['n_same_sign']} / {r['n_compared']}", ""]
                L += md_family(r["family_full"]) + [""]
                continue
            if r.get("family"):
                L += md_family(r["family"]) + [""]
    L += ["## Overview (latest record per run; mean ± SD over seeds)", ""]
    for (ds, mod), g in ov.groupby(["dataset", "mod"]):
        L += [f"**{ds} {mod or ''}**", "", "| method | Macro-F1 | Rare-F1 | n | source | mean wall s |", "|---|---|---|---|---|---|"]
        for _, r in g.sort_values("macro_f1", ascending=False).iterrows():
            L.append(f"| {r['base']} | {_f(r['macro_f1'])} ± {_f(r['macro_f1_sd'])} | {_f(r['rare_f1'])} ± {_f(r['rare_f1_sd'])} | "
                     f"{r['n']} | {r['sources']} | {_f(r['wall_s'], 0)} |")
        L.append("")
    return "\n".join(L)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if math.isnan(float(o)) or math.isinf(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", default="results_archive")
    ap.add_argument("--runs", default="runs/round2_4090")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out or Path(a.runs) / "analysis")
    out.mkdir(parents=True, exist_ok=True)
    df = load_all(Path(a.archive), Path(a.runs))
    if df.empty:
        print("no results found")
        return
    for c in METRICS + ["val_f1"]:
        if c not in df:
            df[c] = np.nan
    gq = df[df.variant.str.startswith("GenQ")]
    ev = df[df.macro_f1.notna()]
    N = {"H1": h1(ev, gq), "H2": h2(ev), "H3": h3(ev), "H4": h4(ev), "H5": h5(ev), "H6": h6(ev), "H7": h7(ev), "H8": h8(ev)}
    ov = overview(ev)
    cov = df.groupby(["source", "dataset"]).size().rename("records").reset_index()
    N["overview"] = ov.to_dict("records")
    N["coverage"] = cov.to_dict("records")
    N["margin"], N["alpha"] = MARGIN, ALPHA
    (out / "numbers_round2.json").write_text(json.dumps(_clean(N), indent=1, ensure_ascii=False))
    (out / "report_round2.md").write_text(report(N, ov, cov))
    df.drop(columns=["prio"]).to_csv(out / "all_runs.csv", index=False)
    print(f"{len(df)} records; wrote {out}/numbers_round2.json, report_round2.md, all_runs.csv")
    for h in ("H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8"):
        print(f"  {h}: {len(N[h])} part(s)" + ("" if N[h] else "  (no data yet)"))


if __name__ == "__main__":
    main()
