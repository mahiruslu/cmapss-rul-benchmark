# Experimental protocol & decisions

Source of truth: the approved thesis proposal (FBE Form 22,
`~/Docs/TEZ/MuammerMahirUslu_248273001013_FBE22_Tez_Basvurusu.pdf`). This file records what the
proposal fixes, where the proposal as written has problems, and what the code must do about them.
Items marked **[ADVISOR]** need sign-off from the advisor (Doç. Dr. Ahmet Cevahir Çınar) before
experiments start, because they change or refine what the proposal commits to.

## 1. Fixed by the proposal (do not change without updating the thesis text)

| Item | Value |
|---|---|
| Dataset | NASA C-MAPSS FD001–FD004 |
| Architectures (7) | CNN (1D conv + GAP), LSTM, Bi-LSTM, GRU, TCN (dilated causal conv), CNN-LSTM, Transformer encoder (MHSA + positional encoding). Head: single linear neuron (regression) |
| Sensors | Drop near-constant channels (1, 5, 6, 10, 16, 18, 19) → 14 sensors + 3 operational settings |
| Normalization | Z-score, statistics fit on training data only |
| Window | W = 30 baseline; sensitivity W ∈ {20, 30, 40, 50} |
| RUL label | Piecewise-linear, RUL_early = 125; sensitivity {100, 125, 130} |
| HPO | Optuna TPE, 50 trials per architecture × subset (1,400 total). Search space: lr log-uniform 1e-5–1e-2, batch {32, 64, 128, 256}, dropout 0.0–0.5, L2 log-uniform 1e-6–1e-2, plus architecture-specific structure |
| Training | Max 100 epochs, early stopping patience 15 on validation RMSE. Final model retrained on train+val, reported on test |
| Metrics | RMSE, MAE, R², PHM08 asymmetric Score; cost: training time, trainable params, inference latency (ms) |
| Seeds | 3 seeds per architecture × subset → 84 final runs |
| Stack | Python, PyTorch 2.x, Optuna, NumPy/Pandas, Matplotlib/Seaborn, Git, MLflow |

## 2. Implementation rules (non-negotiable, no advisor needed)

- **Engine-wise splits.** Train/validation split is by engine unit, never by window. A unit appears
  in exactly one split. Enforced by a unit test.
- **No test-set contact during HPO.** Optuna optimizes validation RMSE only. The official test files
  are touched only for final runs.
- **Test evaluation = last window per test engine**, compared to `RUL_FD00x.txt`. Metrics are
  computed over engines, not over all windows.
- **Normalization statistics** come from the training split of the current fold only. Enforced by
  a unit test.
- **PHM Score is a sum**, so it scales with the number of test engines (100/259/100/248). Compare
  Scores only within a subset; also report mean Score per engine.
- **Latency** measured on one fixed device, CPU, batch size 1, after warm-up, median of N runs.
  This is the number that supports the edge-deployment claim (RQ2). GPU throughput is optional extra.
- Use Optuna `MedianPruner`. It keeps the 50-trial budget but stops hopeless trials early.
- Every run logs config, seed, git commit hash, and metrics to MLflow.

## 3. Problems in the proposal as written

### 3.1 Statistical testing with 3 seeds cannot reach significance  **[ADVISOR]**
The proposal plans paired t-test / Wilcoxon signed-rank tests across architectures using 3 seeds.
With n = 3 pairs, the smallest achievable two-sided Wilcoxon p-value is 0.25, so no result can ever
be significant. A t-test with n = 3 is also very weak, and Friedman over only 4 subsets (n = 4
blocks) has little power.

**Proposed fix:** pair on **test engines**. For each subset, each architecture has one absolute error
per test engine (seed-averaged). Run the paired Wilcoxon test on these (n = 100–259). Use Friedman +
Nemenyi/CD diagrams over engines as blocks. Holm correction for the 21 pairwise comparisons. Report
seed mean ± std separately as a variance measure. This supports H1–H4 and RQ3.

### 3.2 Global Z-score and the fixed sensor list are wrong for FD002/FD004  **[ADVISOR]**
The dropped-sensor list comes from single-condition subsets (FD001/FD003). In FD002/FD004 (6
operating conditions) those channels are not constant, and global Z-score leaves the operating
regime dominating the signal. The proposal lists condition-wise normalization only as a Plan B in
WP-5. Adding it after the fact would mean rerunning everything.

**Proposed fix:** make operating-condition-wise normalization part of the standard pipeline for
FD002/FD004 from the start. Cluster the 3 operational settings (KMeans, k = 6), then Z-score per
cluster with training statistics. Choose the sensors to drop per subset by variance on training data,
and document the choice. It is the same pipeline for all 7 architectures, so fairness is preserved.

### 3.3 W = 30 does not fit every test engine  **[VERIFY IN EDA, then ADVISOR]**
Some test trajectories in FD002 and FD004 are believed to be shorter than 30 cycles (reported
minimums around 21 and 19). W = 40/50 in the sensitivity analysis makes this worse. First confirm
the actual minimum test length per subset in EDA. Then pick one option and write it into the method
section:
- (a) left-pad short sequences (edge-value or zero padding + mask), or
- (b) subset-specific W (e.g. smaller W for FD002/FD004), or
- (c) exclude W values that don't fit from the sensitivity grid for that subset.

Option (a) keeps W uniform across subsets and is the closest to the proposal.

### 3.4 Other things to verify
- The kaynakça dataset URL (`c3.ndc.nasa.gov/dashlink/...`) may be dead. Download from the current
  NASA PCoE data repository and update the reference.
- The validation split ratio is not specified in the proposal. Default: 20% of training engines,
  stratification not needed, split seeded and saved to `configs/`.
- WP-2 text lists only RMSE, MAE and Score; the Method section also has R². Report all four.

## 4. Work plan (next steps)

1. Download C-MAPSS → `data/raw/` (train/test/RUL files for FD001–FD004).
2. `src/rulbench/data.py`: loading, column naming, RUL labelling (piecewise), sensor selection,
   normalization (global + condition-wise), windowing (with padding option).
3. `src/rulbench/splits.py`: engine-wise train/val split, saved split files.
4. `tests/`: leakage tests (unit overlap, normalization fit on train only), label tests, window-shape
   tests.
5. `notebooks/eda.ipynb`: resolve 3.3 (min test lengths), sensor variance per subset, operating
   regime clusters, RUL distributions → thesis Veri bölümü.
6. `src/rulbench/metrics.py` + tests (RMSE, MAE, R², PHM08 Score).
7. Sanity baseline: LSTM on FD001. Expected test RMSE is roughly 13–16. If far off, debug the
   pipeline before adding the other architectures.
