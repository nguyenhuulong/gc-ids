"""Numbers of Sections 5.7 (CTGAN) and 5.8 (distribution shift): Tables 10, 11 and 12 and the statistics quoted in the text.

Usage (from the repository root):
    python analysis/calc_round2.py results_archive analysis/outputs/numbers_round2.json

Inputs
  results_archive/round2/raw/r2_nsl_*.jsonl   NSL-KDD session: C2-CTGAN, GenQ-CTGAN and the core methods, ten seeds
                                              (also carries the KDDTest-21 / unseen-subtype evaluation of every run)
  results_archive/round2/raw/r2_unsw_*.jsonl  UNSW-NB15: C2-CTGAN and GenQ-CTGAN, ten seeds
  results_archive/round2/raw/r2_x_*.jsonl     cross-dataset transfer (binary, six shared features), ten seeds
  results_archive/commit3/raw/unswnb15_s*.jsonl + commit4/raw/ext_unsw_*.jsonl
                                              the ten-seed UNSW-NB15 runs of Table 8, paired with C2-CTGAN on UNSW-NB15
The tests follow PREREG.md (paired t-test, exact Wilcoxon, 95 % bootstrap CI, Holm within each family, TOST +-0.02).
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repository root
from gcids import stats as S  # noqa: E402
from gcids.utils import read_jsonl  # noqa: E402

SP = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results_archive")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("analysis/outputs/numbers_round2.json")
R2, C3, C4 = SP / "round2/raw", SP / "commit3/raw", SP / "commit4/raw"
SEEDS = [42, 123, 456, 789, 1011, 2024, 2025, 3407, 7777, 31337]
MARGIN = 0.02


def sub(name, files):
    d = SP / "_work" / name
    if d.exists():
        shutil.rmtree(d)
    (d / "raw").mkdir(parents=True)
    for f in files:
        shutil.copy(f, d / "raw" / Path(f).name)
    return d


def recs(files):
    out = {}
    for f in files:
        for r in read_jsonl(f):
            out[(r["dataset"], r["seed"], r["variant"])] = r       # last record wins, as in gcids.stats.load_results
    return list(out.values())


def vec(df, ds, v, m, seeds=SEEDS):
    s = df[(df.dataset == ds) & (df.variant == v) & (df.probe == "mlp")].set_index("seed")[m]
    return np.array([s[x] for x in seeds], float)


def tost(d, margin=MARGIN):
    """Two one-sided paired t-tests for |mean difference| < margin; returns the larger one-sided p."""
    n, m, se = len(d), d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    p_lo = 1 - sps.t.cdf((m + margin) / se, n - 1)
    p_hi = sps.t.cdf((m - margin) / se, n - 1)
    return float(max(p_lo, p_hi))


def family(pairs, metric, df_a, df_b, ds, seeds=SEEDS):
    """Paired tests A - B for a family of comparisons; Holm over the family, separately for t and Wilcoxon."""
    rows = []
    for a, b in pairs:
        x, y = vec(df_a, ds, a, metric, seeds), vec(df_b, ds, b, metric, seeds)
        r = S.paired_test(x, y)
        rows.append({"a": a, "b": b, "metric": metric, "mean_a": r["mean_a"], "mean_b": r["mean_b"], "diff": r["mean_diff"],
                     "ci": r["ci_boot"], "t_p": r["t_p"], "w_p": r["wilcoxon_p"], "dz": r["dz"], "tost_p": tost(x - y)})
    for k in ("t_p", "w_p"):
        for r, h in zip(rows, S.holm([r[k] for r in rows])):
            r[k + "_holm"] = h
    return rows


N = {}

# ---------------------------------------------------------------- 5.7 C2-CTGAN on NSL-KDD (one session, ten seeds)
nsl = S.load_results(sub("r2_nsl", sorted(R2.glob("r2_nsl_*.jsonl"))))
assert all(len(nsl[(nsl.variant == v) & (nsl.probe == "mlp")]) == 10 for v in ["C2-CTGAN", "C2-GAN", "C3-realpair", "C1b-noise"])
N["ctgan_nsl"] = {m: family([("C2-CTGAN", "C2-GAN"), ("C2-CTGAN", "C3-realpair"), ("C2-CTGAN", "C1b-noise")], m, nsl, nsl, "nslkdd")
                  for m in ("macro_f1", "rare_f1")}
N["ctgan_nsl_labelfree"] = family([("C2-CTGAN", "C1"), ("C2-CTGAN", "SCARF")], "macro_f1", nsl, nsl, "nslkdd")

# ---------------------------------------------------------------- 5.7 C2-CTGAN on UNSW-NB15 vs the ten-seed runs of Table 8
unsw_ct = S.load_results(sub("r2_unsw", sorted(R2.glob("r2_unsw_*.jsonl"))))
unsw_t8 = S.load_results(sub("t8_unsw", [C3 / "unswnb15_s0.jsonl", C3 / "unswnb15_s1.jsonl", C4 / "ext_unsw_a.jsonl", C4 / "ext_unsw_b.jsonl"]))
N["ctgan_unsw"] = {}
for m in ("macro_f1", "rare_f1"):
    rows = []
    for b in ("C2-GAN", "C3-realpair", "C1b-noise"):
        x, y = vec(unsw_ct, "unswnb15", "C2-CTGAN", m), vec(unsw_t8, "unswnb15", b, m)
        r = S.paired_test(x, y)
        rows.append({"a": "C2-CTGAN", "b": b, "metric": m, "mean_a": r["mean_a"], "mean_b": r["mean_b"], "diff": r["mean_diff"],
                     "ci": r["ci_boot"], "t_p": r["t_p"], "w_p": r["wilcoxon_p"], "dz": r["dz"], "tost_p": tost(x - y)})
    for k in ("t_p", "w_p"):
        for r, h in zip(rows, S.holm([r[k] for r in rows])):
            r[k + "_holm"] = h
    N["ctgan_unsw"][m] = rows

# ---------------------------------------------------------------- generator quality, pools and cost of CTGAN
GQ = ["mmd2", "precision", "recall", "density", "coverage", "c2st_auc", "memorisation"]
N["ctgan_genq"], N["ctgan_pools"], N["cost"] = {}, {}, {}
for ds, files in (("nslkdd", sorted(R2.glob("r2_nsl_*.jsonl"))), ("unswnb15", sorted(R2.glob("r2_unsw_*.jsonl")))):
    rs = [r for r in recs(files) if r["dataset"] == ds]
    gq = [r for r in rs if r["method"] == "GenQ-CTGAN"]
    N["ctgan_genq"][ds] = {k: [float(np.mean([r["genq"]["overall"][k] for r in gq])),
                               float(np.std([r["genq"]["overall"][k] for r in gq], ddof=1)), len(gq)] for k in GQ}
    ct = [r for r in rs if r["method"] == "C2-CTGAN"]
    pools = pd.DataFrame([r["gen_meta"]["pool_counts"] for r in ct])
    N["ctgan_pools"][ds] = {c: [int(pools[c].min()), int(pools[c].max())] for c in pools.columns}
    cost = {}
    for v in sorted({r["variant"] for r in rs if "cost" in r}):
        rv = [r for r in rs if r["variant"] == v and "cost" in r]
        cost[v] = {"wall_seconds": float(np.mean([r["wall_seconds"] for r in rv])),
                   "generator_train_seconds": float(np.mean([r["cost"].get("generator_train", {}).get("seconds", 0.0) for r in rv])),
                   "n": len(rv)}
    N["cost"][ds] = cost
c = N["cost"]["nslkdd"]
N["cost_ratios_nsl"] = {"C2-CTGAN/C2-GAN": c["C2-CTGAN"]["wall_seconds"] / c["C2-GAN"]["wall_seconds"],
                        "C2-CTGAN/C1b-noise": c["C2-CTGAN"]["wall_seconds"] / c["C1b-noise"]["wall_seconds"]}

# ---------------------------------------------------------------- 5.8 Table 11: KDDTest-21 and unseen attack subtypes (NSL session)
T11 = ["S0", "LightGBM", "C1", "C1b-noise", "SCARF", "C2-VAE", "C2-GAN", "C2-CTGAN", "SupCon", "C3-realpair", "GC-mask-GAN"]
rs = [r for r in recs(sorted(R2.glob("r2_nsl_*.jsonl"))) if r["dataset"] == "nslkdd" and "shift" in r]
sh = pd.DataFrame([{"variant": r["variant"], "seed": r["seed"], "kddtest": r["metrics"]["mlp"]["macro_f1"],
                    "kddtest21": r["shift"]["kddtest21"]["macro_f1"], "seen": r["shift"]["seen"]["detection_rate"],
                    "unseen": r["shift"]["unseen"]["detection_rate"]} for r in rs])
sh["gap"] = sh.unseen - sh.seen
N["table11"] = {v: {k: float(sh[sh.variant == v][k].mean()) for k in ("kddtest", "kddtest21", "seen", "unseen", "gap")}
                for v in T11}
piv = sh.pivot(index="seed", columns="variant", values="gap").loc[SEEDS]
aware, free = piv[["SupCon", "C3-realpair", "C2-GAN"]].mean(axis=1).values, piv[["C1", "C1b-noise", "SCARF"]].mean(axis=1).values
r = S.paired_test(aware, free)
N["h5_gap"] = {"label_aware": float(aware.mean()), "label_free": float(free.mean()), "diff": r["mean_diff"], "ci": r["ci_boot"],
               "t_p": r["t_p"], "w_p": r["wilcoxon_p"]}

# ---------------------------------------------------------------- 5.8 Table 12: cross-dataset transfer
T12 = ["S0", "LightGBM", "C1", "C1b-noise", "SCARF", "C2-VAE", "C2-GAN", "C2-CTGAN", "SupCon", "C3-realpair"]
N["table12"], N["h6"], N["kendall"], N["drop"], N["balanced_acc_target"] = {}, {}, {}, {}, {}
for ds, pat in (("x_nslkdd2unswnb15", "r2_x_n2u_*.jsonl"), ("x_unswnb152nslkdd", "r2_x_u2n_*.jsonl")):
    rs = [r for r in recs(sorted(R2.glob(pat))) if r["dataset"] == ds]
    x = pd.DataFrame([{"variant": r["variant"], "seed": r["seed"], "target": r["metrics"]["mlp"]["macro_f1"],
                       "target_bacc": r["metrics"]["mlp"]["balanced_accuracy"],
                       "in_domain": r["extra_tests"]["in_domain"]["macro_f1"]} for r in rs])
    N["table12"][ds] = {v: {k: [float(x[x.variant == v][k].mean()), float(x[x.variant == v][k].std(ddof=1))]
                            for k in ("in_domain", "target")} for v in T12}
    N["balanced_acc_target"][ds] = [float(x.groupby("variant").target_bacc.mean().min()),
                                    float(x.groupby("variant").target_bacc.mean().max())]
    means = x.groupby("variant")[["in_domain", "target"]].mean().loc[T12]
    kt = sps.kendalltau(means.in_domain, means.target)
    N["kendall"][ds] = {"tau": float(kt.statistic), "p": float(kt.pvalue)}
    # in-domain -> target drop of every method (Holm over the ten methods)
    drops = []
    for v in T12:
        a = x[x.variant == v].set_index("seed").loc[SEEDS]
        rr = S.paired_test(a.in_domain.values, a.target.values)
        drops.append({"variant": v, "drop": rr["mean_diff"], "t_p": rr["t_p"], "w_p": rr["wilcoxon_p"]})
    for k in ("t_p", "w_p"):
        for d, h in zip(drops, S.holm([d[k] for d in drops])):
            d[k + "_holm"] = h
    N["drop"][ds] = drops
    # registered family (PREREG H6): C2-GAN vs C3-realpair, C1b-noise, LightGBM on the target test set
    df = x.assign(dataset=ds, probe="mlp", macro_f1=x.target)
    N["h6"][ds] = family([("C2-GAN", "C3-realpair"), ("C2-GAN", "C1b-noise"), ("C2-GAN", "LightGBM")], "macro_f1", df, df, ds)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(N, indent=1, default=float))
shutil.rmtree(SP / "_work", ignore_errors=True)


# ---------------------------------------------------------------- short printout (the values quoted in the paper)
def f(v):
    return "%+.3f" % v


def p(v):
    return "< 0.001" if v < 0.001 else "%.3f" % v


print("Table 10 (C2-CTGAN minus ...; Holm-adjusted t / W)")
for ds, key in (("NSL-KDD", "ctgan_nsl"), ("UNSW-NB15", "ctgan_unsw")):
    for i, b in enumerate(("C2-GAN", "C3-realpair", "C1b-noise")):
        m, q = N[key]["macro_f1"][i], N[key]["rare_f1"][i]
        print("  %-9s %-11s %s (%s to %s) %s / %s | %s (%s to %s) %s / %s | TOST p %s" % (
            ds, b, f(m["diff"]), f(m["ci"][0]), f(m["ci"][1]), p(m["t_p_holm"]), p(m["w_p_holm"]),
            f(q["diff"]), f(q["ci"][0]), f(q["ci"][1]), p(q["t_p_holm"]), p(q["w_p_holm"]), p(m["tost_p"])))
print("  C2-CTGAN mean Macro-F1: NSL-KDD %.3f, UNSW-NB15 %.3f" % (N["ctgan_nsl"]["macro_f1"][0]["mean_a"],
                                                              N["ctgan_unsw"]["macro_f1"][0]["mean_a"]))
for r in N["ctgan_nsl_labelfree"]:
    print("  NSL-KDD vs %-6s %.3f, diff %s, Holm t p %s" % (r["b"], r["mean_b"], f(r["diff"]), p(r["t_p_holm"])))
for ds in ("nslkdd", "unswnb15"):
    g = N["ctgan_genq"][ds]
    print("  %s CTGAN: MMD2 %.4f precision %.2f recall %.2f | training %.0f s | pools %s" % (
        ds, g["mmd2"][0], g["precision"][0], g["recall"][0], N["cost"][ds]["C2-CTGAN"]["generator_train_seconds"],
        N["ctgan_pools"][ds]))
print("  NSL-KDD C2-CTGAN run %.0f s; ratio to C2-GAN %.1f, to C1b-noise %.1f" % (
    N["cost"]["nslkdd"]["C2-CTGAN"]["wall_seconds"], N["cost_ratios_nsl"]["C2-CTGAN/C2-GAN"], N["cost_ratios_nsl"]["C2-CTGAN/C1b-noise"]))
print("Table 11")
for v, t in N["table11"].items():
    print("  %-12s %.3f %.3f %.3f %.3f %+.3f" % (v, t["kddtest"], t["kddtest21"], t["seen"], t["unseen"], t["gap"]))
h = N["h5_gap"]
print("  gap label-aware %.3f vs label-free %.3f: diff %s (%s to %s), t p %s, W p %s" % (
    h["label_aware"], h["label_free"], f(h["diff"]), f(h["ci"][0]), f(h["ci"][1]), p(h["t_p"]), p(h["w_p"])))
print("Table 12 (in-domain / target)")
for v in T12:
    a, b = N["table12"]["x_nslkdd2unswnb15"][v], N["table12"]["x_unswnb152nslkdd"][v]
    print("  %-12s %.3f+-%.3f %.3f+-%.3f | %.3f+-%.3f %.3f+-%.3f" % (v, *a["in_domain"], *a["target"], *b["in_domain"], *b["target"]))
for ds in N["kendall"]:
    print("  %s Kendall tau %.2f (p %.2f); target balanced acc %.2f-%.2f; max Holm p of drops %s" % (
        ds, N["kendall"][ds]["tau"], N["kendall"][ds]["p"], *N["balanced_acc_target"][ds],
        p(max(max(d["t_p_holm"], d["w_p_holm"]) for d in N["drop"][ds]))))
    for r in N["h6"][ds]:
        print("    C2-GAN - %-11s %s  t %s (Holm %s)  W %s (Holm %s)" % (r["b"], f(r["diff"]), p(r["t_p"]), p(r["t_p_holm"]),
                                                                    p(r["w_p"]), p(r["w_p_holm"])))
