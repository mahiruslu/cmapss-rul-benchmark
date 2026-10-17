# cmapss-rul-benchmark

**A standardized benchmark of deep learning architectures for Remaining Useful Life (RUL) prediction
on the NASA C-MAPSS turbofan dataset.**

Code for the MSc thesis *"A Comparative Analysis of Deep Learning Architectures for Remaining Useful
Life Prediction on the C-MAPSS Dataset"* (*Derin Öğrenme Mimarilerinin C-MAPSS Veri Seti Üzerinde
Kalan Faydalı Ömür Tahmini için Karşılaştırmalı Analizi*). Department of Computer Engineering,
Selçuk University. Author: Muammer Mahir Uslu. Advisor: Assoc. Prof. Ahmet Cevahir Çınar.

> **Status:** work in progress. Data pipeline, metrics, training loop and all seven architectures (with
> default-hyperparameter baselines) are done. HPO is next (see
> [Roadmap](#roadmap)).

---

## Why this exists

Dozens of RUL papers report C-MAPSS results for CNN, LSTM, GRU, TCN, Transformer and hybrid models.
Their numbers are rarely comparable, though. Studies differ in sensor selection, normalization,
window length, RUL clipping threshold, validation strategy, hyperparameter budget and even in how the
test set is scored. So when one paper beats another, it is unclear whether the architecture made the
difference or the preprocessing did.

This repository holds all of those choices fixed and changes only the architecture:

- **one preprocessing pipeline**, shared by every model,
- **one hyperparameter budget**: Optuna TPE, 50 trials per architecture × subset,
- **one evaluation protocol**: RMSE, MAE, R², PHM08 Score, plus training time, parameter count
  and inference latency,
- **three training seeds** per configuration, and statistical tests across architectures.

## Research questions

| | Question |
|---|---|
| **RQ1** | Under a standardized pipeline and equal search budget, which architecture predicts RUL most accurately on C-MAPSS? |
| **RQ2** | How does accuracy trade off against computational cost (training time, parameters, latency), and what does that mean for edge deployment? |
| **RQ3** | How do rankings change from FD001 to FD004 as the number of operating conditions and fault modes increases? |

## Architectures

| Family | Model | Notes |
|---|---|---|
| Convolutional | **CNN** | 1D convolutions + global average pooling |
| | **TCN** | dilated causal convolutions, residual blocks |
| Recurrent | **LSTM** | |
| | **Bi-LSTM** | bidirectional |
| | **GRU** | |
| Hybrid | **CNN-LSTM** | convolutional feature extractor → LSTM |
| Attention | **Transformer** | encoder only, multi-head self-attention + positional encoding |

All models share the same input `(batch, window, 17)` and a single linear output neuron.

## Dataset

[NASA C-MAPSS](https://doi.org/10.1109/PHM.2008.4711414) (Saxena et al., 2008): run-to-failure
simulations of turbofan engines with 21 sensors and 3 operational settings.

| Subset | Train units | Test units | Operating conditions | Fault modes | Shortest test engine |
|---|---:|---:|---:|---:|---:|
| FD001 | 100 | 100 | 1 | 1 (HPC) | 31 cycles |
| FD002 | 260 | 259 | 6 | 1 (HPC) | 21 cycles |
| FD003 | 100 | 100 | 1 | 2 (HPC, fan) | 38 cycles |
| FD004 | 249 | 248 | 6 | 2 (HPC, fan) | 19 cycles |

The raw files are not stored in this repository. `scripts/download_data.py` downloads them from the
NASA PCoE mirror and checks the SHA-256 of all 12 files.

## Preprocessing pipeline

Every architecture goes through the same steps (`src/rulbench/data.py`, config in `configs/data.yaml`):

1. **Features:** 14 sensors + 3 operational settings. Sensors 1, 5, 6, 10, 16, 18, 19 are dropped
   because they are near-constant within each operating condition (checked on all four subsets).
2. **RUL labels:** piecewise-linear, clipped at `RUL_early = 125`. Sensitivity: {100, 125, 130}.
3. **Normalization:** Z-score per operating condition. KMeans (k = 6) on the operational settings
   for FD002/FD004, k = 1 for FD001/FD003. Fit on training units only.
4. **Windows:** sliding windows, `W = 30`. Sensitivity: {20, 30, 40, 50}. The test set uses the
   last window of each engine. Engines shorter than W are left-padded, and the padded count is
   reported.
5. **Split:** engine-wise, 80/20 train/validation, split seed fixed and committed in
   `configs/splits/`. A unit never appears in both train and validation.

The test set is never used during hyperparameter search.

## Evaluation

- **Accuracy:** RMSE, MAE, R², and the asymmetric PHM08 Score (late predictions are penalized
  more). They are computed over test engines, one prediction per engine.
- **Cost:** training time, trainable parameters, and inference latency (CPU, batch size 1, median
  after warm-up).
- **Statistics:** paired Wilcoxon signed-rank tests on per-engine errors, Friedman test with
  critical-difference diagrams, and Holm correction. Seed variance is reported as mean ± std.

Full protocol and the reasoning behind each choice: [`docs/decisions.md`](docs/decisions.md).

## Getting started

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned and installed automatically.

```bash
git clone https://github.com/mahiruslu/cmapss-rul-benchmark.git
cd cmapss-rul-benchmark

uv sync                                   # create .venv and install all dependencies
uv run python scripts/check_env.py        # verify PyTorch and CUDA/MPS
uv run python scripts/download_data.py    # fetch C-MAPSS into data/raw/ and verify checksums
uv run pytest                             # run tests (including data-leakage checks)
```

Minimal usage:

```python
from rulbench.data import load_subset, prepare
from rulbench.splits import get_split

raw = load_subset("FD001")
train_units, val_units = get_split("FD001", raw.train["unit"].unique())
d = prepare(raw, train_units, val_units, window=30, rul_early=125)

d.X_train.shape   # (n_windows, 30, 17)
d.X_test.shape    # (100, 30, 17), last window per test engine
```

## PyCharm

Open the repository folder; the interpreter is `.venv` (created by `uv sync`). Shared run
configurations live in `.run/` and appear in the run menu: **Tests**, **Check env**,
**Download data**, **Baseline (LSTM, FD001)** (edit its parameters for other models/subsets) and
**MLflow UI** (then open http://127.0.0.1:5000).

## Repository layout

```
configs/
  data.yaml             shared preprocessing config
  splits/               fixed engine-wise train/val splits (committed)
data/raw/               C-MAPSS files (downloaded, not tracked)
docs/decisions.md       experimental protocol and design decisions
notebooks/              exploratory data analysis
scripts/
  check_env.py          environment check
  download_data.py      dataset download + checksum verification
src/rulbench/
  data.py               loading, labels, normalization, windowing
  splits.py             engine-wise splits
  utils.py              seeding, device selection
  models/               architecture implementations
tests/                  unit tests, including leakage tests
```

## Roadmap

- [x] Environment, project scaffold
- [x] Data download with checksum verification
- [x] Shared preprocessing pipeline and engine-wise splits
- [x] Leakage tests (unit overlap, normalization fit on training data only)
- [x] Exploratory data analysis (scripts/eda.py, thesis figures)
- [x] Metrics module (RMSE, MAE, R², PHM08 Score)
- [x] Seven architectures behind a common interface
- [x] Training loop, early stopping, MLflow logging
- [x] Default-hyperparameter baseline grid, 7 architectures × 4 subsets
- [ ] Optuna HPO (7 architectures × 4 subsets × 50 trials)
- [ ] Final runs (3 seeds), statistical analysis, Pareto analysis
- [ ] Trained weights and full results

## Reproducibility

- Pinned dependencies (`uv.lock`) and Python version (`.python-version`)
- Dataset checksums
- Committed data splits
- All random seeds fixed (`rulbench.utils.set_seed`)
- Every run logs its config, seed and git commit to MLflow

## References

- Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for aircraft
  engine run-to-failure simulation. *PHM 2008*. https://doi.org/10.1109/PHM.2008.4711414
- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation
  hyperparameter optimization framework. *KDD '19*. https://doi.org/10.1145/3292500.3330701

## Citation

A citation entry will be added once the thesis is published.
