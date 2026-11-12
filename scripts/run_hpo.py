"""WP-4 hyperparameter optimisation: 7 architectures x 4 subsets x 50 Optuna TPE trials.

Usage (several workers can run at the same time; every study resumes where it stopped):
  RULBENCH_DEVICE=mps uv run python scripts/run_hpo.py --worker 0 --n-workers 3
  RULBENCH_DEVICE=mps uv run python scripts/run_hpo.py --worker 1 --n-workers 3
  RULBENCH_DEVICE=cpu uv run python scripts/run_hpo.py --worker 2 --n-workers 3
Outputs: results/hpo/db/*.db (Optuna storage, gitignored), results/hpo/trials/*.csv,
results/hpo/best/*.json.
"""

import argparse
import time

from rulbench.hpo import N_TRIALS, run_study

ORDER = ["cnn", "lstm", "bilstm", "gru", "tcn", "cnn_lstm", "transformer"]
# heaviest subsets first so that workers finish at roughly the same time
SUBSETS = ["FD004", "FD002", "FD003", "FD001"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--models", nargs="*", default=ORDER)
    ap.add_argument("--subsets", nargs="*", default=SUBSETS)
    ap.add_argument("--n-trials", type=int, default=N_TRIALS)
    ap.add_argument("--max-epochs", type=int, default=100)
    args = ap.parse_args()

    jobs = [(m, s) for s in args.subsets for m in args.models]
    mine = jobs[args.worker :: args.n_workers]
    print(f"worker {args.worker}/{args.n_workers}: {len(mine)} studies", flush=True)
    for m, s in mine:
        t0 = time.perf_counter()
        study = run_study(m, s, n_trials=args.n_trials, max_epochs=args.max_epochs)
        best = study.best_trial if study.best_trial else None
        print(
            f"{m:12s} {s}  best val RMSE {best.value:.3f} (trial {best.number})  "
            f"{(time.perf_counter() - t0) / 60:.1f} min",
            flush=True,
        )


if __name__ == "__main__":
    main()
