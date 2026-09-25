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

**Proposed fix (implemented, `ConditionNormalizer`):** operating-condition-wise Z-score is part of
the standard pipeline. KMeans (k = 6) on the 3 operational settings, fit on training units only,
then per-condition mean/std for the 14 sensors. The 3 settings are Z-scored globally. FD001/FD003
use k = 1 (plain global Z-score), so it is the same pipeline for all 7 architectures.

**Verified on the data (2026-09-25):** globally, no sensor is constant in FD002/FD004. Within an
operating condition, sensors 1, 5, 6, 10, 16, 18 and 19 are near-constant in both (max
within-condition std: s1/s5/s18/s19 = 0, s6 ≤ 0.023, s10 ≤ 0.007, s16 ≤ 0.004). **So the proposal's
fixed 14-sensor list holds for all four subsets once condition-wise normalization is applied.** No
per-subset sensor selection is needed. Note that in FD003, s6 and s10 are not exactly constant
globally; they are dropped anyway to keep one feature set across subsets.

After the pipeline, val/test sensor std is 0.83–0.95 on all four subsets (split seed 0).

### 3.3 W = 30 does not fit every test engine  **[VERIFIED; ADVISOR sign-off on padding]**
Test trajectory lengths (checked on the raw files):

| Subset | Test units | Min length | Units < 30 | Units < 50 |
|---|---|---|---|---|
| FD001 | 100 | 31 | 0 | 7 |
| FD002 | 259 | 21 | 6 | 24 |
| FD003 | 100 | 38 | 0 | 3 |
| FD004 | 248 | 19 | 11 | 20 |

**Implemented option (a):** `last_windows` left-pads short test engines by repeating their first
observed row (edge padding). W stays uniform across subsets, as in the proposal. The number of padded
engines is stored (`PreparedData.test_padded`) and must be reported. Training/validation windows
never need padding (minimum training length is 128 cycles). With W = 50, 20–24 engines are padded in
FD002/FD004. Report this next to the sensitivity analysis.

### 3.4 Other decisions and things to verify
- **Dataset source:** the kaynakça URL (`c3.ndc.nasa.gov/dashlink/...`) is outdated. Data is
  downloaded from the NASA PCoE repository mirror
  (`phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip`)
  by `scripts/download_data.py`, which checks the SHA-256 of all 12 files. Update the reference.
- **Validation split:** 20% of training engines, engine-wise, split seed 0. It is fixed and committed
  in `configs/splits/` and shared by every architecture and training seed.
- **Test target (decided 2026-09-25, revised same day):** the primary test target is the
  **official, unclipped true RUL** from `RUL_FD00x.txt` (`PreparedData.y_test`). Metrics on the
  target clipped at RUL_early = 125 are logged as a secondary result (`y_test_clipped`,
  `test_clipped_*` in MLflow), only for comparison with papers that clip. Training labels stay
  piecewise-linear (clipped at 125); only the test target is unclipped. When comparing with the
  literature, state which convention each paper uses.
- **Validation metric:** early stopping and HPO use RMSE over all validation windows (labels clipped
  at RUL_early), which is a more stable signal than one window per engine. Test uses last window per
  engine only.
- WP-2 text lists only RMSE, MAE and Score; the Method section also has R². Report all four.

## 4. Work plan (next steps)

1. ~~Download C-MAPSS~~ done (`scripts/download_data.py`).
2. ~~`data.py`~~ done: loading, piecewise RUL, fixed features, condition-wise normalization,
   windows, test edge-padding.
3. ~~`splits.py`~~ done: engine-wise split, saved in `configs/splits/`.
4. ~~tests~~ done: `tests/test_data.py` (leakage, labels, windows, padding, real-data checks).
5. `notebooks/eda.ipynb`: figures for the thesis Veri bölümü (sensor trends, operating regime
   clusters, RUL/length distributions, correlation matrices). The numbers in 3.2/3.3 are already
   verified.
6. ~~`metrics.py`~~ done (RMSE, MAE, R², PHM08 Score summed + per-engine mean), tested against
   sklearn and hand-computed Score values.
7. ~~Sanity baseline~~ done, see §5.
8. The remaining 6 architectures (CNN, Bi-LSTM, GRU, TCN, CNN-LSTM, Transformer) in
   `src/rulbench/models/`, same `(B, W, F) -> (B,)` interface, baseline-run each on FD001.
9. `hpo.py`: Optuna TPE + MedianPruner around `train.fit` (`on_epoch` hook), search space from §1.
10. EDA notebook (figures for the Veri bölümü).

## 5. Baseline results (default LSTM, no HPO, seed 0, split seed 0)

LSTM: 2 layers × 64 hidden, dropout 0.2, 56,641 parameters. Adam lr 1e-3, batch 256, max 100
epochs, patience 15. Apple M-series (MPS). `scripts/train_baseline.py`.

| Subset | Condition norm | Val RMSE | **Test RMSE (official)** | Test RMSE (clip 125) | Score (official) |
|---|---|---|---|---|---|
| FD001 | – (k = 1) | 13.89 | **15.66** | 14.55 | 436 |
| FD004 | yes (k = 6) | 14.92 | **26.78** | 14.87 | 4,685 |
| FD004 | **no** (ablation) | 17.69 | **30.28** | 19.43 | 8,601 |

- FD001 is in the expected 13–16 range (both conventions), so the pipeline is sound.
- FD004 with condition-wise normalization: 26.78 official / 14.87 clipped. The clipped number beats
  many published FD004 numbers (often 20–28 for LSTM/CNN, mostly reported with clipping). Checked for leakage: validation RMSE (held-out training engines, no test data) agrees
  with test RMSE, and turning condition-wise normalization off costs 3.5 RMSE points (official) / 4.6 (clipped). **The gain
  comes from preprocessing, not the model.** This supports the thesis claim that preprocessing
  choices confound published architecture comparisons. Worth a dedicated ablation in the thesis
  (condition norm on/off × 7 architectures on FD002/FD004).
- Clipping the test target matters a lot on FD004 (14.9 vs 26.8), because many test engines have a
  true RUL far above 125. Always state which convention a compared paper uses.
- CPU latency (batch 1) ≈ 0.36 ms for the LSTM.
