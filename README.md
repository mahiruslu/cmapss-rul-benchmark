# rulbench — C-MAPSS RUL Benchmark

MSc thesis code (Selçuk Üniversitesi, Bilgisayar Mühendisliği):
*A Comparative Analysis of Deep Learning Architectures for Remaining Useful Life Prediction on the C-MAPSS Dataset.*

Seven architectures (CNN, LSTM, Bi-LSTM, GRU, TCN, CNN-LSTM, Transformer) compared under one fixed
preprocessing pipeline, equal Optuna (TPE) search budget, and identical metrics (RMSE, MAE, R², PHM08 Score).

## Setup

```bash
uv sync                                  # creates .venv (Python 3.12) and installs everything
uv run python scripts/check_env.py       # verify torch / MPS / CUDA
uv run pytest                            # tests
```

## Layout

```
configs/        experiment YAMLs
data/raw/       C-MAPSS txt files (not tracked)
src/rulbench/   package: data, splits, metrics, models, train, hpo
scripts/        entry points
tests/          unit tests (incl. leakage checks)
notebooks/      EDA
```
