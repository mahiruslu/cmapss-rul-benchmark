"""Train one model with default hyperparameters on one subset and report test metrics.

Usage: uv run python scripts/train_baseline.py --model lstm --subset FD001 --seed 0
"""

import argparse
import subprocess
from dataclasses import asdict

import mlflow
import yaml

from rulbench.data import load_subset, prepare
from rulbench.metrics import evaluate
from rulbench.models import build_model
from rulbench.splits import get_split
from rulbench.train import TrainConfig, count_parameters, cpu_latency_ms, fit, predict
from rulbench.utils import get_device, set_seed


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lstm")
    ap.add_argument("--subset", default="FD001")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-config", default="configs/data.yaml")
    ap.add_argument("--max-epochs", type=int, default=100)
    args = ap.parse_args()

    dcfg = yaml.safe_load(open(args.data_config))
    raw = load_subset(args.subset, dcfg["root"])
    tr_u, va_u = get_split(
        args.subset,
        raw.train["unit"].unique(),
        dcfg["split"]["val_fraction"],
        dcfg["split"]["seed"],
    )
    data = prepare(
        raw,
        tr_u,
        va_u,
        window=dcfg["window"],
        rul_early=dcfg["rul_early"],
        include_settings=dcfg["include_settings"],
        condition_norm=dcfg["condition_norm"],
        clip_test_target=dcfg["clip_test_target"],
    )

    set_seed(args.seed)
    device = get_device()
    model = build_model(args.model, n_features=len(data.features), window=dcfg["window"])
    tcfg = TrainConfig(seed=args.seed, max_epochs=args.max_epochs)

    mlflow.set_experiment("baseline")
    with mlflow.start_run(run_name=f"{args.model}-{args.subset}-s{args.seed}"):
        mlflow.log_params(
            {
                "model": args.model,
                "subset": args.subset,
                "git": git_commit(),
                "device": str(device),
                **dcfg,
                **asdict(tcfg),
            }
        )
        res = fit(model, data.X_train, data.y_train, data.X_val, data.y_val, tcfg, device)
        for h in res.history:
            mlflow.log_metrics(
                {"train_rmse": h["train_rmse"], "val_rmse": h["val_rmse"]}, step=h["epoch"]
            )

        pred = predict(model, data.X_test, device)
        test = evaluate(data.y_test, pred)
        test_raw = evaluate(data.y_test_unclipped, pred)
        cost = {
            "params": count_parameters(model),
            "train_time_s": res.train_time_s,
            "latency_ms_cpu_b1": cpu_latency_ms(model, dcfg["window"], len(data.features)),
            "best_epoch": res.best_epoch,
            "best_val_rmse": res.best_val_rmse,
        }
        mlflow.log_metrics({f"test_{k}": v for k, v in test.items()})
        mlflow.log_metrics({f"test_unclipped_{k}": v for k, v in test_raw.items()})
        mlflow.log_metrics(cost)

    print(f"\n{args.model} {args.subset} seed={args.seed} device={device}")
    print(f"  best epoch {res.best_epoch}/{res.epochs_run}, val RMSE {res.best_val_rmse:.2f}")
    print(
        "  test (clipped@{}): ".format(dcfg["rul_early"])
        + "  ".join(f"{k}={v:.3f}" for k, v in test.items())
    )
    print("  test (unclipped):  " + "  ".join(f"{k}={v:.3f}" for k, v in test_raw.items()))
    print(
        f"  params={cost['params']:,}  train={cost['train_time_s']:.1f}s  "
        f"latency={cost['latency_ms_cpu_b1']:.3f} ms (CPU, batch=1)"
    )


if __name__ == "__main__":
    main()
