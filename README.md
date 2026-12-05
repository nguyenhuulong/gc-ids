# GC-IDS

[![DOI](https://zenodo.org/badge/1443840377.svg)](https://doi.org/10.5281/zenodo.23907846)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code and result archive for the article **"Generative-Augmented Contrastive Representation Learning for Network Intrusion
Detection: A Comparison of CVAE and CGAN as View Generators"** (Generative-Contrastive framework, GC), Journal of Science and
Technique, Section on Information and Communication Technology, Le Quy Don Technical University. Version `2.0`.

**Contents:** [Overview](#overview) · [Main findings](#main-findings) · [Results](#results) · [Full tables](RESULTS.md) · [Run](#run)

**Archived versions.** Every release is archived on Zenodo. The concept DOI
[10.5281/zenodo.23907846](https://doi.org/10.5281/zenodo.23907846) (badge above) always resolves to the latest version, which
is the one cited in the article; each release also has its own version DOI, listed on the Zenodo page.

> **About the numbers.** The code is a clean PyTorch implementation written from the authors' design notes; an earlier
> implementation used for preliminary experiments was not preserved. Every number in the article was produced by this code with leakage-free preprocessing and a
> **reduced, shared training budget** (`configs/fast.yaml`). Hyper-parameters were not tuned per method.

## Overview

**Question.** In contrastive pretraining for intrusion detection, does it help to replace one of the two views by a
sample from a class-conditional generator? If it does, how much comes from the generator and how much from the class
labels that condition it?

**The framework (GC, method `C2-*`).** For a training record `x` of class `y`, one view is a synthetic record drawn from a
generator conditioned on `y`, and the other is `x` with light Gaussian noise (σ = 0.05). The two form the positive pair of
a SimCLR-style (NT-Xent) pretraining. The encoder is then frozen and an MLP probe is trained on its embeddings. Labels
never enter the contrastive loss, but they decide the positive pairs (and train the auxiliary classifier of the cGAN), so
GC is label-conditioned rather than self-supervised.

```mermaid
flowchart LR
  X["real record x, class y"] -->|class y| G["conditional generator<br/>cVAE / cWGAN-GP / CTGAN"]
  G --> A["view A: synthetic record of class y"]
  X -->|add noise| B["view B: noisy x"]
  A --> E["shared encoder<br/>NT-Xent loss"]
  B --> E
  E --> P["frozen encoder + MLP probe"]
```

**Compared methods.** The label-role controls separate the effect of the labels from that of the generated samples.

| Group | Methods |
|---|---|
| GC (generated view) | `C2-VAE`, `C2-GAN`, `C2-CTGAN` |
| Label-role controls | `SupCon` (supervised contrastive), `C3-realpair` (a real record of the same class instead of a generated one), `GC-mask-VAE`, `GC-mask-GAN` (same-class negatives removed), `C2-GAN-noAux` (cGAN without auxiliary classifier) |
| Contrastive baselines | `C1` (random masking), `C1b-noise` (Gaussian noise), `SCARF`, `C1b-mixup` (mixup with a same-class record) |
| Supervised | `S0` (same encoder, end to end), `S1` (`S0` with cGAN oversampling), `LightGBM`, `FT-Transformer`, `TabNet` |

## Main findings

**With the class labels available, class-conditional generators are not worth their cost as view generators** on these
two benchmarks. Relative to Gaussian-noise SimCLR (`C1b-noise`) on NSL-KDD, a run takes 252 s with the cVAE, 532 s
with the cGAN and about 17 times as long with CTGAN, against 136 s for `C1b-noise`.

1. **cVAE and cGAN views add nothing beyond the labels.** Over ten seeds on NSL-KDD, `C2-GAN` does not differ from
   `SupCon`, `C3-realpair` or `C2-VAE`, and `C1b-noise` is ahead of it by 0.038 Macro-F1. On UNSW-NB15, `SupCon` and
   `C3-realpair` are ahead of it by 0.024 and 0.021. Whether class-aware pairing helps depends on the dataset: it hurts
   on NSL-KDD and helps against noise-only views on UNSW-NB15, where `C1` and `S0` are still ahead of `C2-GAN`.
2. **Better cluster geometry comes from class-aware pairing.** On NSL-KDD the Silhouette of `C2-GAN` is
   0.210 against 0.063 for `C1`, but `SupCon` (0.202) and `C3-realpair` (0.219) reach it without a
   generator, and the more compact embedding does not give better detection.
3. **Pooled MMD² does not track downstream results.** The cGAN is far closer to the real data than the cVAE, yet across
   generator checkpoints Macro-F1 does not follow MMD² (Spearman ρ = 0.01; NSL-KDD, three seeds, exploratory).
4. **A stronger tabular generator helps, within limits.** On NSL-KDD `C2-CTGAN` beats same-class real pairing by 0.040
   Macro-F1 despite a higher MMD², but stays below `C1` and `SCARF`; on UNSW-NB15 it is equivalent to real pairing
   (±0.02). It costs about 17 times the training time of `C1b-noise`.
5. **Strong tabular baselines matter.** On UNSW-NB15 LightGBM reaches 0.519 Macro-F1, above every neural method, and a
   longer training budget (tested for `S0` and `C2-GAN`) does not close the gap.
6. **Within-benchmark scores do not carry over.** Across datasets every method falls from 0.82–0.90 binary Macro-F1 to
   0.19–0.50, and the best target score in both directions is label-free. Within NSL-KDD every method detects unseen
   attack subtypes far less often than seen ones.

## Results

Every number below is taken from `analysis/outputs/`. All methods share one reduced training budget (TabNet excepted)
and are evaluated on the official test partitions. [RESULTS.md](RESULTS.md) has all metrics, embedding quality, per-class
generator quality, unseen subtypes, costs and figures.

### Classification (six seeds, mean ± standard deviation)

| Method | NSL-KDD Macro-F1 | NSL-KDD Rare-F1 | UNSW-NB15 Macro-F1 | UNSW-NB15 Rare-F1 |
|---|--:|--:|--:|--:|
| S0 | 0.608 ± 0.027 | 0.275 ± 0.067 | 0.406 ± 0.005 | 0.087 ± 0.007 |
| S1 | 0.581 ± 0.043 | 0.233 ± 0.097 | 0.433 ± 0.011 | 0.132 ± 0.023 |
| LightGBM | 0.547 ± 0.008 | 0.145 ± 0.018 | **0.519 ± 0.003** | **0.310 ± 0.007** |
| FT-Transformer | 0.563 ± 0.014 | 0.210 ± 0.043 | 0.418 ± 0.006 | 0.091 ± 0.012 |
| TabNet | 0.577 ± 0.035 | 0.240 ± 0.077 | 0.398 ± 0.016 | 0.097 ± 0.007 |
| C1 | **0.623 ± 0.019** | 0.319 ± 0.053 | 0.387 ± 0.017 | 0.092 ± 0.010 |
| C1b-noise | 0.594 ± 0.016 | 0.321 ± 0.026 | 0.348 ± 0.015 | 0.061 ± 0.006 |
| C1b-mixup | 0.602 ± 0.023 | 0.310 ± 0.045 | 0.351 ± 0.007 | 0.056 ± 0.009 |
| SCARF | 0.618 ± 0.020 | **0.348 ± 0.047** | 0.380 ± 0.007 | 0.073 ± 0.007 |
| C2-VAE | 0.550 ± 0.014 | 0.151 ± 0.029 | 0.391 ± 0.008 | 0.083 ± 0.015 |
| **C2-GAN** | 0.558 ± 0.010 | 0.186 ± 0.020 | 0.374 ± 0.008 | 0.066 ± 0.008 |
| SupCon | 0.552 ± 0.018 | 0.163 ± 0.034 | 0.394 ± 0.011 | 0.088 ± 0.006 |
| C3-realpair | 0.546 ± 0.024 | 0.161 ± 0.058 | 0.394 ± 0.008 | 0.077 ± 0.014 |
| GC-mask-VAE | 0.571 ± 0.026 | 0.199 ± 0.071 | 0.383 ± 0.005 | 0.072 ± 0.008 |
| GC-mask-GAN | 0.554 ± 0.023 | 0.169 ± 0.037 | 0.376 ± 0.015 | 0.069 ± 0.011 |

Rare classes are those under 1.5 % of the training data: R2L and U2R (NSL-KDD); Analysis, Backdoor, Shellcode and
Worms (UNSW-NB15). Bold values are the best of each column; the reference method `C2-GAN` is bold by name.

### Paired comparison with `C2-GAN` (Macro-F1, ten seeds, Holm-adjusted)

A positive difference means the method is better than `C2-GAN`.

| Method | NSL-KDD: method − C2-GAN (95% CI) | p (t / Wilcoxon) | UNSW-NB15: method − C2-GAN (95% CI) | p (t / Wilcoxon) |
|---|--:|--:|--:|--:|
| S0 | +0.047 (+0.025 to +0.070) | 0.016 / 0.029 | +0.035 (+0.030 to +0.039) | <0.001 / 0.016 |
| C1 | +0.066 (+0.052 to +0.082) | <0.001 / 0.016 | +0.016 (+0.008 to +0.022) | 0.010 / 0.029 |
| C1b-noise | +0.038 (+0.023 to +0.053) | 0.007 / 0.023 | −0.021 (−0.030 to −0.014) | 0.005 / 0.016 |
| SCARF | +0.070 (+0.053 to +0.088) | <0.001 / 0.016 | +0.007 (+0.002 to +0.013) | 0.062 / 0.074 |
| C2-VAE | −0.005 (−0.024 to +0.013) | 1.000 / 1.000 | +0.018 (+0.012 to +0.024) | 0.002 / 0.016 |
| SupCon | 0.000 (−0.017 to +0.020) | 1.000 / 1.000 | +0.024 (+0.017 to +0.030) | <0.001 / 0.016 |
| C3-realpair | −0.006 (−0.025 to +0.013) | 1.000 / 1.000 | +0.021 (+0.016 to +0.027) | <0.001 / 0.016 |
| GC-mask-GAN | −0.002 (−0.018 to +0.013) | 1.000 / 1.000 | +0.001 (−0.005 to +0.006) | 0.734 / 0.770 |

### Generator quality

| Dataset, generator | MMD² (lower is better) | Precision | Recall |
|---|--:|--:|--:|
| NSL-KDD, cVAE | 0.0281 | 0.725 | 0.002 |
| NSL-KDD, cGAN | 0.0017 | 0.605 | 0.503 |
| NSL-KDD, CTGAN | 0.0083 | 0.375 | 0.936 |
| UNSW-NB15, cVAE | 0.0615 | 0.453 | 0.000 |
| UNSW-NB15, cGAN | 0.0017 | 0.672 | 0.686 |
| UNSW-NB15, CTGAN | 0.0113 | 0.486 | 0.931 |

Pooled over classes, on the training split. cVAE and cGAN: six seeds. CTGAN: ten seeds, run in separate sessions.

<img src="results_archive/figures_paper/fig4_dial.png" alt="Macro-F1 of C2 against generator MMD2 over training checkpoints" width="800">

*Generator-quality dial on NSL-KDD (three seeds): MMD² of the generator against Macro-F1 of C2 at each checkpoint.*

### Stronger generator: CTGAN (Macro-F1, ten seeds)

| Comparison | Difference (95% CI) | p (t / Wilcoxon) |
|---|--:|--:|
| NSL-KDD: C2-CTGAN − C2-GAN | +0.037 (+0.015 to +0.057) | 0.020 / 0.027 |
| NSL-KDD: C2-CTGAN − C3-realpair | +0.040 (+0.027 to +0.052) | <0.001 / 0.012 |
| NSL-KDD: C2-CTGAN − C1b-noise | +0.009 (−0.010 to +0.028) | 0.420 / 0.695 |
| UNSW-NB15: C2-CTGAN − C2-GAN | +0.016 (+0.011 to +0.020) | <0.001 / 0.006 |
| UNSW-NB15: C2-CTGAN − C3-realpair | −0.006 (−0.010 to −0.001) | 0.039 / 0.084 |
| UNSW-NB15: C2-CTGAN − C1b-noise | +0.036 (+0.030 to +0.044) | <0.001 / 0.006 |

Against the label-free methods of the same session, `C2-CTGAN` (0.587) remains below `C1` (0.614) and `SCARF` (0.637)
on NSL-KDD. These two comparisons are exploratory. On UNSW-NB15 the other methods come from the ten-seed runs above.

### Cross-dataset shift (binary Macro-F1, six shared features, ten seeds)

| Method | Train NSL-KDD: in-domain | → tested on UNSW-NB15 | Train UNSW-NB15: in-domain | → tested on NSL-KDD |
|---|--:|--:|--:|--:|
| S0 | 0.861 ± 0.011 | 0.380 ± 0.014 | 0.860 ± 0.030 | 0.185 ± 0.067 |
| LightGBM | 0.826 ± 0.010 | 0.331 ± 0.001 | 0.903 ± 0.001 | 0.384 ± 0.015 |
| C1 | 0.820 ± 0.016 | 0.475 ± 0.054 | 0.859 ± 0.008 | 0.443 ± 0.098 |
| C1b-noise | 0.841 ± 0.017 | 0.364 ± 0.067 | 0.835 ± 0.008 | 0.282 ± 0.050 |
| SCARF | 0.815 ± 0.013 | 0.501 ± 0.006 | 0.852 ± 0.008 | 0.335 ± 0.085 |
| C2-VAE | 0.864 ± 0.018 | 0.380 ± 0.056 | 0.850 ± 0.007 | 0.318 ± 0.030 |
| **C2-GAN** | 0.834 ± 0.013 | 0.455 ± 0.046 | 0.857 ± 0.008 | 0.343 ± 0.089 |
| C2-CTGAN | 0.842 ± 0.012 | 0.464 ± 0.059 | 0.858 ± 0.010 | 0.328 ± 0.062 |
| SupCon | 0.857 ± 0.010 | 0.399 ± 0.052 | 0.856 ± 0.007 | 0.345 ± 0.050 |
| C3-realpair | 0.857 ± 0.007 | 0.384 ± 0.052 | 0.854 ± 0.005 | 0.317 ± 0.057 |

Models are trained and selected on the source dataset only. The variation over seeds on the target is large, so the
rankings under shift are fragile.

### Limitations

* GC depends on the class labels. Settings with few or no labels, and diffusion generators, are not reported.
* NSL-KDD and UNSW-NB15 are old benchmarks; cross-dataset shift covers only these two, as a binary task.
* One reduced, shared training budget and one hyper-parameter setting, with no per-method tuning.
* GPU training is not bit-wise reproducible: the same configuration and seed varied by 0.032 Macro-F1 on average (up to
  0.045). The gain of `C2-CTGAN` over `C2-GAN` on UNSW-NB15 (+0.016) is smaller than this.
* Three-seed results are exploratory. The planned experiments that were not run or not completed are listed in
  [PREREG.md](PREREG.md).

## What is in the repository
| Path | Content |
|---|---|
| `gcids/` | data loading and preprocessing (including the KDDTest-21 / unseen-subtype evaluation and the cross-dataset feature mapping), models, losses, generators (cVAE, cWGAN-GP with auxiliary classifier, CTGAN), contrastive methods, probes, metrics, generator-quality metrics, baselines, statistics, figures |
| `configs/` | `base.yaml` (defaults and variant definitions), one file per dataset, `fast.yaml` (budget of all reported results), `ext.yaml` (longer budget, cGAN without auxiliary classifier), `round2.yaml` (CTGAN and cross-dataset variants), ablation files |
| `tests/` | 24 unit and end-to-end tests (leakage rules, losses, metrics, statistics, every method on toy data, CTGAN pools, cross-dataset schema) |
| `results_archive/` | raw result lines (`*.jsonl`), summary tables, figures and run logs of the six Kaggle sessions behind the article |
| `RESULTS.md` | full result tables and figures |
| `analysis/` | scripts that recompute every number of the article from `results_archive/` (outputs in `analysis/outputs/`) |
| `kaggle/` | the notebook cells that were run on Kaggle (T4 GPUs) |
| `PREREG.md` | hypotheses and tests of the CTGAN and distribution-shift experiments, written before their results existed, with the deviations from that plan |
| `REPRODUCE.md` | which command produced which result file |
| `DECISIONS.md` | every design choice that the design notes did not fix |

## Install
```bash
pip install -r requirements.txt       # install the CUDA build of torch matching your driver first
pip install --no-deps pytorch-tabnet  # optional, only for the TabNet baseline
python -m pytest -q tests             # 24 tests, about one minute on a CPU
```

## Data (not redistributed)
Download the public datasets and place the files exactly as follows.
```
data/nslkdd/KDDTrain+.txt            data/nslkdd/KDDTest+.txt                      (NSL-KDD, Tavallaee et al. 2009)
data/unswnb15/UNSW_NB15_training-set.csv   data/unswnb15/UNSW_NB15_testing-set.csv   (UNSW-NB15, Moustafa and Slay 2015)
```
Several public copies of UNSW-NB15 carry the two partition files under swapped names (the file called *training-set* has
82,332 rows). The loader detects this and follows the dataset paper: training partition 175,341 rows, testing partition
82,332 rows. The 80/20 train/validation split is drawn from the training partition with the run seed; the one-hot
encoder and the min-max scaler are fitted on the 80 % training part only. KDDTest-21 is the subset of KDDTest+ with a
difficulty level below 21; it needs no extra file.

## Run
```bash
# one dataset, one seed, the reduced budget used in the article
python -m gcids.run --dataset nslkdd --config configs/base.yaml configs/nslkdd.yaml configs/fast.yaml --seeds 42 --device cuda
# CTGAN view generator (NSL-KDD runs also report KDDTest-21 and seen / unseen attack subtypes)
python -m gcids.run --dataset nslkdd --config configs/base.yaml configs/nslkdd.yaml configs/fast.yaml configs/round2.yaml \
       --seeds 42 --variants C2-CTGAN GenQ-CTGAN --device cuda
# cross-dataset transfer (binary, six shared features): x_nslkdd2unswnb15 or x_unswnb152nslkdd
python -m gcids.run --dataset x_nslkdd2unswnb15 --config configs/base.yaml configs/fast.yaml configs/round2.yaml --seeds 42 --device cuda
python -m gcids.report --results results       # tables (CSV and LaTeX) from results/raw
```
Runs are resumable: a finished (dataset, seed, variant) is skipped; results are appended to `results/raw/*.jsonl`.
`--variants` selects variants, `--shard i/n` splits the seeds over processes, `--out` chooses the result file.
`REPRODUCE.md` lists the exact commands behind each file of `results_archive/`.

## Methods (variant ids as in the article)
S0 and S1 (supervised, S1 = cGAN oversampling); C1 (random masking), C1b-noise, C1b-mixup; C2-VAE, C2-GAN and C2-CTGAN (generated
view A plus noisy real view B); label-role controls SupCon, C3-realpair (same-class real partner), GC-mask-GAN/VAE (same-class
negatives removed); SCARF; LightGBM, FT-Transformer, TabNet; `GenQ-VAE` / `GenQ-GAN` / `GenQ-CTGAN` (generator quality: MMD²,
Wasserstein, correlation difference, precision/recall, density/coverage, classifier two-sample test, memorization); `*-long` and
`*-noAux` variants of `configs/ext.yaml`.

## Reproducibility notes
* Seeds fix Python, NumPy and PyTorch RNGs; within a seed all methods share the split and the cached generator, so the paired
  tests are valid. Each result line stores the config hash, GPU name and library versions (results were produced on Tesla T4 GPUs,
  torch 2.11 with CUDA 12.8 / 13.0, Python 3.13, ctgan 0.13.0).
* **GPU training is not bit-wise reproducible.** Re-running the same configuration and seed on another machine changed the
  Macro-F1 of a seed by 0.032 on average (up to 0.045) over three seeds and three independent runs of C2-GAN on NSL-KDD. The
  statistics of the article average over this noise; small per-seed differences should not be over-interpreted. Expect
  your numbers to differ from `results_archive/` by about this amount per seed.
* `analysis/` recomputes the tables of the article from the archived raw files:
  ```bash
  python analysis/calc_numbers.py results_archive analysis/outputs/numbers.json         # NSL-KDD
  python analysis/calc_unsw.py    results_archive analysis/outputs/numbers_unsw.json    # UNSW-NB15
  python analysis/calc_ext.py     results_archive analysis/outputs/numbers_ext.json     # ten-seed tests, longer budget, noAux
  python analysis/calc_round2.py  results_archive analysis/outputs/numbers_round2.json  # CTGAN and distribution shift
  python analysis/fig_dial.py     analysis/outputs/numbers.json analysis/outputs/fig4_dial.png
  ```

## Scope and limitations
Only NSL-KDD and UNSW-NB15 were evaluated. A CIC-IDS2017 loader is included but was not used for the article. The code of
Kang et al. (M2M-VAEGAN) is not included. See the article for the limitations of the study and `PREREG.md` for the planned
experiments that were not run.

## Licence and citation
MIT licence (`LICENSE`). If you use this code or the archived results, please cite the article and this archive
(see also `CITATION.cff`, or use "Cite this repository" on GitHub).

```bibtex
@software{nguyen_gcids_2026,
  author    = {Nguyễn, Hữu Long and Nguyễn, Việt Hùng},
  title     = {{GC-IDS}: code and results for ``Generative-Augmented Contrastive Representation Learning
               for Network Intrusion Detection: A Comparison of CVAE and CGAN as View Generators''},
  year      = {2026},
  version   = {2.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.23907846},
  url       = {https://doi.org/10.5281/zenodo.23907846}
}
```
