# Pre-registration of the revision-round-2 experiments

Written on 2026-11-10, **before** any of the experiments below were run, except Kaggle run A (C2-CTGAN with full labels and the NSL-KDD shift subsets; finished 2026-11-10 evening), whose results were seen before H2 was extended to C2-CTGAN. H1 and H5 were registered before run A. The analysis code (`analysis/calc_round2.py`)
implements exactly these tests; any deviation will be reported as such in the paper.

## Common protocol

* Seeds: 42, 123, 456, 789, 1011, 2024, 2025, 3407, 7777, 31337 (ten) unless stated; E5 uses the first five.
* Primary metric: Macro-F1 of the MLP probe on the official test partition. Secondary: Rare-F1, Rare-Recall,
  rare-class PR-AUC (threshold-free), G-mean, Silhouette.
* Paired comparisons over seeds: paired t-test (primary), exact Wilcoxon signed-rank test, 95 % bootstrap CI of the mean
  difference (10,000 resamples), Cohen's d_z. Holm correction within each family listed below.
* Equivalence: two one-sided t-tests (TOST) with margin **±0.02 Macro-F1** (smaller than the 0.032 mean run-to-run
  spread measured on the GPU). "Equivalent" is claimed only when TOST p < 0.05; "no detectable difference" otherwise.
* Budget: `configs/fast.yaml` (the paper's budget) unless stated; E4 uses `configs/full.yaml`.

## Hypotheses and families

| Id | Question | Comparison (family) | Prediction of the round-1 conclusion |
|---|---|---|---|
| H1 | Does a stronger conditional generator help? | C2-CTGAN and C2-DDPM vs C2-GAN, C3-realpair, C1b-noise (per dataset; 6 comparisons) | fidelity improves (lower MMD²) but Macro-F1 does not exceed C3-realpair |
| H2 | Do generated views help when labels are scarce? | at 1 %, 5 %, 20 % labels: C2-GAN, C2-DDPM, C2-CTGAN vs C3-realpair (semi objective, same labelled set) (per dataset and fraction; 3 comparisons) | open; the generator is expected to matter most at 1 %, where real same-class partners are few |
| H3 | Do label-free generative views beat label-free augmentations? | G-DDPM-edit, G-VAE-recon vs C1, C1b-noise, SCARF (per dataset and fraction; 6 comparisons) | open |
| H4 | Does label-free pretraining help when labels are scarce? | best label-free contrastive method (chosen on VALIDATION Macro-F1) vs S0 and LightGBM (per dataset and fraction; 2 comparisons) | open |
| H5 | Mechanism: does class-aware pairing hurt unseen attack subtypes (NSL-KDD)? | detection rate on unseen-subtype attacks minus on seen-subtype attacks, label-aware (SupCon, C3-realpair, C2-GAN) vs label-free (C1, C1b-noise, SCARF) | the gap is larger for label-aware methods |
| H6 | Cross-dataset shift (binary, shared features) | every method: target-test vs in-domain Macro-F1; C2-GAN vs C3-realpair, C1b-noise, LightGBM (per direction; 3 comparisons) | all methods degrade; no method is robust |
| H7 | Do the round-1 conclusions survive the full budget? | Tab. 8 family under `full.yaml` | same signs as with the reduced budget |
| H8 | Is the ranking robust to tau, sigma, batch size, projection size? | Kendall's tau between the method ranking at each setting and at the base setting (E5) | ranking stable (tau > 0.6) |

## What would change the paper's conclusion

* If H2 shows C2-* > C3-realpair (Holm p < 0.05 with both tests) at some label fraction, the paper will state that
  class-conditional generators **do** add value in the label-scarce regime and quantify it.
* If H3 shows a label-free generative view > the best label-free augmentation, the paper will report a positive result
  for generative views without labels.
* If H1 shows C2-DDPM or C2-CTGAN > C3-realpair, the claim "fidelity does not drive downstream results" is withdrawn.

## Addendum (2026-11-20, before any run on the RTX 4090 machine)

Written after Kaggle run A (C2-CTGAN, NSL-KDD shift subsets) and run B (cross-dataset NSL-KDD <-> UNSW-NB15) had been
seen; nothing of E1-E8 below had been run.

* **Third dataset (E6, E8).** CIC-IDS2017 is added with the same protocol. Cleaning (`gcids/data.py`, fixed before any
  CIC-IDS2017 result was seen): identifier columns (flow id, IPs, source port, timestamp) dropped, destination port
  kept as a feature; rows with inf/NaN and exact duplicates dropped; constant columns dropped; labels grouped into
  attack families (BENIGN, DoS, DDoS, PortScan, BruteForce, WebAttack, Bot; "Attempted" flows of the corrected version
  dropped); families with < 500 records dropped (Infiltration, Heartbleed); seeded caps of 150,000 benign and 50,000
  records per attack family; one fixed stratified 70/30 split (seed 0), then the usual seeded 80/20 train/validation
  split. H1-H4 are evaluated on CIC-IDS2017 as a further family per dataset (E8 has only 1 % and 5 % labels).
* **Three-dataset shift (E7).** The four directions involving CIC-IDS2017 use the shared binary schema of run B
  (duration, source/destination bytes, same-IP-and-port flag, protocol, service; CIC-IDS2017: Flow Duration in us
  converted to s, forward/backward payload bytes, service from the destination port). If the CIC-IDS2017 version has no
  Protocol column, the protocol feature is dropped for those directions. H6 is tested per direction as registered.
* **E1 controls.** C2-GAN, C3-realpair, SupCon and GenQ-GAN are re-run in E1 so that C2-DDPM is compared with controls
  from the same machine and the E5 base ranking comes from the same machine as the sweep.
* **Analysis rules made explicit** (`analysis/calc_round2.py`): a paired comparison uses the seeds both methods have in
  the same source (Kaggle session or 4090 run) when there are >= 5, otherwise records are combined (flagged "mixed");
  "A > B" requires Holm p < 0.05 in both the paired t-test and the Wilcoxon test; H4 picks the best label-free method
  on mean validation Macro-F1; H5 is tested as the per-seed mean (unseen minus seen detection rate) of the label-aware
  methods minus that of the label-free methods (paired over seeds; H5 predicts a negative difference); H8 uses the
  reduced-budget records of the first five seeds as the base ranking.
* **Known before this addendum** (reported as such in the paper): run A refuted H5 on NSL-KDD with the reduced budget,
  and C2-CTGAN exceeded C3-realpair on NSL-KDD (which triggers the pre-registered withdrawal of the fidelity claim,
  although CTGAN has a HIGHER MMD² than the cGAN); run B showed that every method degrades under the NSL-KDD <-> UNSW-NB15
  shift.

---

## Deviations from this plan (added on 2026-12-05, after all runs; the text above is unchanged from commit f537fec)

**Experiments that were run and are reported** (ten seeds, `configs/fast.yaml`; numbers in `analysis/calc_round2.py`):

* H1, CTGAN only. The family is C2-CTGAN versus C2-GAN, C3-realpair and C1b-noise, i.e. three comparisons per dataset
  and metric instead of six. On UNSW-NB15, C2-CTGAN was run in its own session and is paired by seed with the ten-seed
  runs of `results_archive/commit3` and `commit4` (Table 8 of the article), not with runs of the same session.
* H5 (unseen attack subtypes, NSL-KDD) and H6 (cross-dataset transfer between NSL-KDD and UNSW-NB15), as planned.

**Experiments not run or not completed** for lack of GPU time:

* Not run: C2-DDPM with full labels (part of H1), the label-free generative views with full labels (part of H3, E2), the
  CIC-IDS2017 experiments (E6, E8, and the CIC-IDS2017 directions of E7), the full-budget repetition (H7) and the
  sensitivity grid (H8).
* Not completed: the label-scarce protocol (H2, H3, H4; E3), which includes C2-DDPM runs. It was started on 2026-11-20
  on a two-GPU RTX 4090 machine and stopped after 202 of 840 planned runs (at most four of ten seeds per cell). These
  partial results are not used in the article.

The partial results and the code for the experiments above are not part of this version of the repository. They remain in
its git history (commit f537fec).

**Analyses added after the plan.** On NSL-KDD, C2-CTGAN was also compared with the label-free methods C1 and SCARF of the
same session (two comparisons, Holm-adjusted together), and the drop from in-domain to target Macro-F1 of every method was
tested (Holm over the ten methods). These analyses are exploratory.

**Outcome against the decision rules.** H1: on NSL-KDD C2-CTGAN exceeds C3-realpair (+0.040 Macro-F1, Holm-adjusted
p < 0.001 / 0.012), so the claim "fidelity does not drive downstream results" is withdrawn as stated above; the article
only claims that pooled MMD² does not track downstream results and reports that CTGAN has a higher MMD² but a much higher
recall than the cGAN. On UNSW-NB15 C2-CTGAN is equivalent to C3-realpair (TOST p < 0.001). H5: the prediction is not
supported (the gap is smaller, not larger, for the label-aware methods). H6: all methods degrade, as predicted.
