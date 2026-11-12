"""WP-4 hyperparameter optimisation: 7 architectures x 4 subsets x 50 Optuna TPE trials.

Start as many workers as you like; each takes the next unclaimed study (dynamic queue), heaviest
subsets first, or lightest first with --reverse. Every study resumes where it stopped.
  RULBENCH_DEVICE=mps uv run python scripts/run_hpo.py
  RULBENCH_DEVICE=cpu uv run python scripts/run_hpo.py --reverse
After a crash, remove stale claims: rm results/hpo/claims/*.lock
Outputs: results/hpo/db/*.db (Optuna storage, gitignored), results/hpo/trials/*.csv,
results/hpo/best/*.json.
"""

import argparse
import time

from rulbench.hpo import N_TRIALS, claim, release, run_study

ORDER = ["cnn", "lstm", "bilstm", "gru", "tcn", "cnn_lstm", "transformer"]
# heaviest subsets first so that workers finish at roughly the same time
SUBSETS = ["FD004", "FD002", "FD003", "FD001"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reverse", action="store_true", help="take the lightest studies first")
    ap.add_argument("--tag", default="", help="free label so supervisors can count workers")
    ap.add_argument("--models", nargs="*", default=ORDER)
    ap.add_argument("--subsets", nargs="*", default=SUBSETS)
    ap.add_argument("--n-trials", type=int, default=N_TRIALS)
    ap.add_argument("--max-epochs", type=int, default=100)
    args = ap.parse_args()

    jobs = [(m, s) for s in args.subsets for m in args.models]
    if args.reverse:
        jobs = jobs[::-1]
    for m, s in jobs:
        if not claim(m, s):
            continue
        try:
            t0 = time.perf_counter()
            study = run_study(m, s, n_trials=args.n_trials, max_epochs=args.max_epochs)
            done = [t for t in study.trials if t.state.name == "COMPLETE"]
            if done:
                best = min(done, key=lambda t: t.value)
                msg = f"best val RMSE {best.value:.3f} (trial {best.number})"
            else:
                msg = "no completed trial (check results/hpo/trials)"
            print(f"{m:12s} {s}  {msg}  {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
        except BaseException:
            release(m, s)  # let another worker resume it
            raise


if __name__ == "__main__":
    main()
