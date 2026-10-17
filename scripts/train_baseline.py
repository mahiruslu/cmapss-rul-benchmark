"""Train one model with default hyperparameters on one subset and report test metrics.

Usage: uv run python scripts/train_baseline.py --model lstm --subset FD001 --seed 0
"""

import argparse

from rulbench.experiment import load_data_config, run
from rulbench.train import TrainConfig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lstm")
    ap.add_argument("--subset", default="FD001")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-config", default="configs/data.yaml")
    ap.add_argument("--max-epochs", type=int, default=100)
    args = ap.parse_args()

    r = run(
        args.model,
        args.subset,
        args.seed,
        dcfg=load_data_config(args.data_config),
        tcfg=TrainConfig(seed=args.seed, max_epochs=args.max_epochs),
    )
    print(f"\n{r['model']} {r['subset']} seed={r['seed']} device={r['device']}")
    print(f"  best epoch {r['best_epoch']}/{r['epochs_run']}, val RMSE {r['best_val_rmse']:.2f}")
    for prefix, label in (("test_", "official RUL"), ("test_clipped_", "clipped     ")):
        vals = {
            k[len(prefix) :]: v
            for k, v in r.items()
            if k.startswith(prefix) and (prefix == "test_clipped_" or "clipped" not in k)
        }
        print(f"  test ({label}): " + "  ".join(f"{k}={v:.3f}" for k, v in vals.items()))
    print(
        f"  params={r['params']:,}  train={r['train_time_s']:.1f}s  "
        f"latency={r['latency_ms_cpu_b1']:.3f} ms (CPU, batch=1)"
    )


if __name__ == "__main__":
    main()
