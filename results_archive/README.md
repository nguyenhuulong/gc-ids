# Result archive

`commit1` to `commit4` are the four Kaggle sessions behind Sections 5.1 to 5.6 of the article, and `round2` holds the two
Kaggle sessions behind Sections 5.7 (CTGAN) and 5.8 (distribution shift): run A (`r2_nsl_*`, `r2_unsw_*`, logs `a1` to `a4`)
and run B (`r2_x_*`, logs `b1` to `b4`). See `../REPRODUCE.md` for the commands. Each folder has `raw/` (one JSON line per
dataset, seed and variant with metrics of both probes, embedding metrics, generator-quality metrics, shift evaluations, cost
and config hash), `tables/` (summary tables written by `gcids.report`), `figures/` and `logs/` where they exist.
Embedding files (`emb/*.npz`) and cached generators are not included. `figures_paper/fig4_dial.png` is Fig. 4 of the article;
Fig. 3 is in `commit4/figures/` and Fig. 2 in `commit1/figures/` (NSL-KDD) and `commit3/figures/` (UNSW-NB15).
Tables of a single session contain only the variants and seeds of that session; the article combines sessions with `../analysis/`.
