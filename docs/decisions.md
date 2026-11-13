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
8. ~~All 7 architectures~~ done (`src/rulbench/models/`), shared regression head, baseline on
   FD001 in §6.
8b. **Decide `include_settings` before HPO** (§6, [ADVISOR]).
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

## 6. Seven-architecture baseline on FD001 (defaults, no HPO, seed 0)

All models share the regression head (dropout → FC 32 → ReLU → 1). Defaults are untuned
starting points, not a fair comparison: the equal-budget HPO is what makes it fair.

| Model | Params | Best epoch | Val RMSE | Test RMSE (official) | Test RMSE (clip 125) | Score (official) | CPU latency b=1 |
|---|---|---|---|---|---|---|---|
| CNN | 49,089 | 32 | 20.11 | 20.22 | 19.11 | 1,507 | 0.13 ms |
| LSTM | 56,641 | 13 | 13.89 | 15.66 | 14.55 | 436 | 0.36 ms |
| Bi-LSTM | 145,985 | 9 | 14.19 | **14.78** | 13.73 | 372 | 0.67 ms |
| GRU | 43,009 | 8 | 13.99 | 15.61 | 14.36 | 521 | 0.36 ms |
| TCN | 25,057 | 7 | 25.06 | 21.87 | 20.48 | 1,484 | 0.27 ms |
| CNN-LSTM | 35,233 | 10 | 16.10 | 16.20 | 14.91 | 595 | 0.29 ms |
| Transformer | 70,209 | 6 | 13.37 | 15.98 | 14.92 | 500 | 0.19 ms |

### 6.1 CNN and TCN underperform with default hyperparameters
Diagnosed, not a bug: evaluated in eval mode, CNN reaches train RMSE 5.8 vs val 20.7 (memorization,
not a BatchNorm train/eval issue). TCN's val RMSE is best at epoch 7 and rises while train RMSE keeps
falling. Both are overfitting with the default capacity/regularization. **Not hand-tuned on purpose**
(that would give them extra, unequal tuning); the HPO search space (dropout up to 0.5, L2, channel
count, depth) is where this gets fixed.

### 6.2 Operational settings as input features  **[ADVISOR, decide before HPO]**
The proposal uses 14 sensors + 3 operational settings. In FD001/FD003 (one operating condition) the
settings are pure noise (os3 constant, os1/os2 jitter). Evidence, retrained, seed 0:

| Subset | Model | Test RMSE with settings (17 feat.) | without (14 feat.) | Δ |
|---|---|---|---|---|
| FD001 | LSTM | 15.66 | 15.01 | −0.65 |
| FD001 | CNN | 20.22 | 19.18 | −1.04 |
| FD001 | TCN | 21.87 | 19.59 | −2.28 |
| FD004 | LSTM | 26.78 | 26.89 | +0.11 |
| FD004 | CNN | 29.94 | 29.75 | −0.19 |

Also, zeroing the settings at inference (no retraining) moves TCN's FD001 val RMSE from 25.1 to
33.9: it learned to rely on noise. Settings hurt on FD001 and are neutral on FD004, where
condition-wise normalization already removes the regime effect. **Recommendation: drop the settings
for all subsets (14 features)**, one uniform rule. It is a deviation from the proposal, so it needs
advisor sign-off. Single seed, so the FD001 deltas are indicative; all five point the same way or
are neutral.

## 7. WP-1..WP-3 close-out (2026-10-17)

- 7 × 4 default-hyperparameter grid done: `scripts/run_baseline_grid.py` → `results/baseline/`
  (per-run JSON incl. per-engine test predictions for engine-paired tests; `grid.csv`);
  checkpoints in `checkpoints/baseline/` (gitignored). Numbers: `docs/tez-notlari.md` §2.6.
- EDA for the thesis: `scripts/eda.py` → `results/figures/eda/`, `results/eda/summary.json`.
  New finding: in two-fault-mode subsets (FD003/FD004) s7, s12, s15, s20, s21 move in opposite
  directions across engines (rising share 0.44/0.56 vs 0/1 in FD001), so their average correlation
  with RUL collapses. s2, s3, s4, s11, s17 are consistent.
- Reference check: several seminar/proposal references could not be found or were wrong (incl.
  He et al. 2023 "ARMA-DSGCN", which is in the proposal). Only verified sources are cited in the
  thesis draft. Details: `docs/tez-notlari.md` §6.
- Still blocking WP-4: decision on 17 vs 14 input features (§6.2) and the statistical test plan (§3.1).

## 8. Decisions taken 2026-11-02 (advisor-facing items resolved by the student)

- **Input features: 14 sensors only** (`include_settings: false`). The 3 operational settings are
  no longer model inputs; in FD002/FD004 they are still used to find the operating condition for
  condition-wise normalization. Rationale: §6.2. Deviation from the proposal (17 features).
  Default-architecture parameter counts with 14 inputs: CNN 48,129; LSTM 55,873; Bi-LSTM 144,449;
  GRU 42,433; TCN 24,673; CNN-LSTM 34,753; Transformer 70,017.
  The WP-3 grid in `results/baseline/` used 17 features and is kept as the documented WP-3 result;
  the 14-feature reference grid is `results/baseline_14feat/` (`scripts/run_baseline_grid.py`).
- **Statistical testing: engine-paired.** For each subset, per-engine absolute test errors
  (seed-averaged) are compared between architectures with the paired Wilcoxon signed-rank test
  (n = 100/259/100/248), Friedman test + critical-difference diagram over engines as blocks, Holm
  correction for the 21 pairwise comparisons. Seed mean ± std reported separately. 3 seeds kept.
  Per-engine predictions are already stored in every run JSON (`test_units`, `test_pred`).

## 9. WP-4 completed (2026-11-13)

- HPO: 28 studies × 50 Optuna TPE trials (seed 0), MedianPruner (5 startup trials, 10 warm-up
  epochs), objective = best validation RMSE (max 100 epochs, patience 15), 14 features.
  37 % of trials pruned; ~39 h compute on an Apple M4 (2–3 MPS + 1 CPU worker, dynamic queue).
  Results: `results/hpo/` (trials CSV, best JSON, summary.csv). Optuna DBs in `results/hpo/db/`.
- Incident: 3 concurrent MPS workers exhausted the 16 GB shared memory; OOM was misrecorded as
  "pruned". `tcn_FD004` and `bilstm_FD004` were discarded (`results/hpo/db_discarded/`) and
  re-run from scratch; OOM is now a worker resource error excluded from the budget.
- **Final-training protocol decision.** The proposal says "retrain on train+val". Implemented
  as fixed `best_epoch` epochs without validation, it underperformed early-stopped training on
  the training split (diagnostic on 4 cases, then 28 cases: ES better in 18/28, mean 0.30 RMSE,
  Bi-LSTM FD001 by 2.16). Main result = **early stopping on the fixed validation engines, 3 seeds**
  (`results/final/`); proposal protocol kept as ablation A6 (`results/final_retrain/`).
- HPO lowered validation RMSE in 27/28 studies (mean 2.0) but test RMSE only in 17/28 (mean
  −1.03 cycles): large gains for TCN/CNN/CNN-LSTM (overfitting at defaults), none for the
  recurrent models (GRU +0.38 on average). Winner's-curse effect of picking the minimum over 50
  noisy trials on small validation sets (FD001: 20 engines).
- Figures: `results/figures/wp4/`; report: `tools/build_ip_report.py` → `IP1-4_Ilerleme_Raporu.docx`.
- Next (WP-5): engine-paired Wilcoxon / Friedman / CD diagrams on `results/final/runs/*.json`.
