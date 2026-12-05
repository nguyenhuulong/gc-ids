# GC-IDS

[![DOI](https://zenodo.org/badge/1443840377.svg)](https://doi.org/10.5281/zenodo.23907846)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code and result archive for the article **"Generative-Augmented Contrastive Representation Learning for Network Intrusion
Detection: A Comparison of CVAE and CGAN as View Generators"** (Generative-Contrastive framework, GC), Journal of Science and
Technique, Section on Information and Communication Technology, Le Quy Don Technical University. Version `2.0`.

**Archived versions.** Every release is archived on Zenodo. The concept DOI
[10.5281/zenodo.23907846](https://doi.org/10.5281/zenodo.23907846) (badge above) always resolves to the latest version, which
is the one cited in the article; each release also has its own version DOI, listed on the Zenodo page.

> **About the numbers.** The code is a clean PyTorch implementation written from the authors' design notes; an earlier
> implementation used for preliminary experiments was not preserved. Every number in the article was produced by this code with leakage-free preprocessing and a
> **reduced, shared training budget** (`configs/fast.yaml`). Hyper-parameters were not tuned per method.

## What is in the repository
| Path | Content |
|---|---|
| `gcids/` | data loading and preprocessing (including the KDDTest-21 / unseen-subtype evaluation and the cross-dataset feature mapping), models, losses, generators (cVAE, cWGAN-GP with auxiliary classifier, CTGAN), contrastive methods, probes, metrics, generator-quality metrics, baselines, statistics, figures |
| `configs/` | `base.yaml` (defaults and variant definitions), one file per dataset, `fast.yaml` (budget of all reported results), `ext.yaml` (longer budget, cGAN without auxiliary classifier), `round2.yaml` (CTGAN and cross-dataset variants), ablation files |
| `tests/` | 24 unit and end-to-end tests (leakage rules, losses, metrics, statistics, every method on toy data, CTGAN pools, cross-dataset schema) |
| `results_archive/` | raw result lines (`*.jsonl`), summary tables, figures and run logs of the six Kaggle sessions behind the article |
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
