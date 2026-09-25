# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`rulbench` is MSc thesis code: a standardized benchmark of seven deep learning architectures (CNN, LSTM, Bi-LSTM, GRU, TCN, CNN-LSTM, Transformer) for Remaining Useful Life (RUL) prediction on NASA C-MAPSS. The point of the thesis is a **fair comparison**, so every model must go through:

- one fixed preprocessing pipeline (shared, not per-model),
- an equal Optuna TPE hyperparameter search budget,
- identical metrics: RMSE, MAE, R², and the PHM08 asymmetric Score.

Any change that gives one architecture different data handling, budget, or evaluation breaks the experimental design.

## Commands

Environment is managed with `uv` (Python 3.12 pinned in `.python-version`; `requires-python >=3.11,<3.13`).

```bash
uv sync                                   # create .venv and install deps (incl. dev group)
uv run python scripts/check_env.py        # verify torch + CUDA/MPS availability
uv run pytest                             # all tests
uv run pytest tests/test_smoke.py::test_seed_is_reproducible   # single test
uv run ruff check .                       # lint (rules E,F,I,UP,B; line length 100)
uv run ruff format .                      # format
```

## Architecture

Package under `src/rulbench/`: `data` (loading + shared preprocessing pipeline, `prepare()`), `splits` (engine-wise, persisted in `configs/splits/`), `metrics`, `train` (shared loop, cost metrics), `models` (registry `build_model`, 7 architectures, shared `regression_head`), `utils`. Still to come: `hpo`. Data: `uv run python scripts/download_data.py` (SHA-256 verified).

- `rulbench.utils.set_seed` seeds Python/NumPy/Torch RNGs — call it at the start of every run for reproducibility.
- `rulbench.utils.get_device` picks CUDA > MPS (Apple Silicon, local dev) > CPU; training is expected to also run on Colab/HPC CUDA, so avoid device-specific code paths.
- `configs/` holds experiment YAMLs; `scripts/` holds entry points; `notebooks/` is for EDA.
- Tests are meant to include **data-leakage checks** (e.g. normalization fit only on training data, no engine-unit overlap between train/validation splits).

## Data & outputs

- C-MAPSS raw `.txt` files go in `data/raw/` and are not tracked. `data/processed/`, `mlruns/`, `mlartifacts/`, `outputs/`, `checkpoints/`, model weights (`*.pt`, `*.pth`, `*.ckpt`) and Optuna SQLite DBs are gitignored — never commit them.
- Experiment tracking uses MLflow; HPO uses Optuna.

## Decisions

Read `docs/decisions.md` before touching data, splits, metrics or evaluation. It holds the fixed protocol from the approved thesis proposal, known problems in it (statistical testing, FD002/FD004 normalization, window length vs. short test engines), and the next-step work plan.

## Thesis notes

`docs/tez-notlari.md` (Turkish) is the single place where every thesis-relevant finding is collected
for writing the thesis: numbers, which thesis chapter they belong to, how to reproduce them, and
whether they are final (**kesin**) or preliminary (**ön sonuç**). Whenever a run, check or decision
produces something the thesis text will need (a result, an ablation, a deviation from the proposal,
a literature-comparison caveat), add it there in the same change. Keep `docs/decisions.md` for the
technical record in English.

## Git

Never add AI attribution anywhere: no `Co-Authored-By: Claude` (or any AI) trailers, no "Generated with Claude Code" lines, no session links in commit messages, PR descriptions, or files.
