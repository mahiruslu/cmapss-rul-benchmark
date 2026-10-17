"""One end-to-end run: data -> model -> train -> evaluate -> log (MLflow + JSON + checkpoint)."""

from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import asdict
from pathlib import Path

import mlflow
import numpy as np
import torch
import yaml

from rulbench.data import PreparedData, load_subset, prepare
from rulbench.metrics import evaluate
from rulbench.models import build_model
from rulbench.splits import get_split
from rulbench.train import TrainConfig, count_parameters, cpu_latency_ms, fit, predict
from rulbench.utils import get_device, set_seed


def git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True)
        return out.strip()
    except Exception:
        return "unknown"


def load_data_config(path: str | Path = "configs/data.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def prepare_subset(subset: str, dcfg: dict) -> PreparedData:
    raw = load_subset(subset, dcfg["root"])
    tr_u, va_u = get_split(
        subset, raw.train["unit"].unique(), dcfg["split"]["val_fraction"], dcfg["split"]["seed"]
    )
    return prepare(
        raw,
        tr_u,
        va_u,
        window=dcfg["window"],
        rul_early=dcfg["rul_early"],
        include_settings=dcfg["include_settings"],
        condition_norm=dcfg["condition_norm"],
    )


def run(
    model_name: str,
    subset: str,
    seed: int = 0,
    dcfg: dict | None = None,
    tcfg: TrainConfig | None = None,
    model_params: dict | None = None,
    experiment: str = "baseline",
    results_dir: str | Path | None = "results/baseline",
    checkpoint_dir: str | Path | None = "checkpoints/baseline",
    data: PreparedData | None = None,
) -> dict:
    """Train and evaluate one (model, subset, seed). Returns a flat result record."""
    dcfg = dcfg or load_data_config()
    tcfg = tcfg or TrainConfig(seed=seed)
    model_params = model_params or {}
    data = data or prepare_subset(subset, dcfg)

    set_seed(seed)
    device = get_device()
    model = build_model(
        model_name, n_features=len(data.features), window=dcfg["window"], **model_params
    )
    tag = f"{model_name}_{subset}_s{seed}"

    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=tag):
        mlflow.log_params(
            {
                "model": model_name,
                "subset": subset,
                "seed": seed,
                "git": git_commit(),
                "device": str(device),
                **{f"data.{k}": v for k, v in dcfg.items() if k != "split"},
                **asdict(tcfg),
                **{f"model.{k}": v for k, v in model_params.items()},
            }
        )
        res = fit(model, data.X_train, data.y_train, data.X_val, data.y_val, tcfg, device)
        for h in res.history:
            mlflow.log_metrics(
                {"train_rmse": h["train_rmse"], "val_rmse": h["val_rmse"]}, step=h["epoch"]
            )
        pred = predict(model, data.X_test, device)
        test = evaluate(data.y_test, pred)
        test_clip = evaluate(data.y_test_clipped, pred)
        cost = {
            "params": count_parameters(model),
            "train_time_s": res.train_time_s,
            "latency_ms_cpu_b1": cpu_latency_ms(model, dcfg["window"], len(data.features)),
            "best_epoch": res.best_epoch,
            "epochs_run": res.epochs_run,
            "best_val_rmse": res.best_val_rmse,
        }
        mlflow.log_metrics({f"test_{k}": v for k, v in test.items()})
        mlflow.log_metrics({f"test_clipped_{k}": v for k, v in test_clip.items()})
        mlflow.log_metrics(cost)

    record = {
        "model": model_name,
        "subset": subset,
        "seed": seed,
        "device": str(device),
        "machine": platform.machine(),
        "git": git_commit(),
        **{f"test_{k}": v for k, v in test.items()},
        **{f"test_clipped_{k}": v for k, v in test_clip.items()},
        **cost,
    }
    if results_dir is not None:
        out = Path(results_dir) / "runs"
        out.mkdir(parents=True, exist_ok=True)
        detail = {
            **record,
            "train_config": asdict(tcfg),
            "model_params": model_params,
            "data_config": dcfg,
            "history": res.history,
            # per-engine predictions: needed later for engine-paired statistical tests
            "test_units": data.u_test.tolist(),
            "test_true": data.y_test.tolist(),
            "test_pred": np.round(pred, 4).tolist(),
            "test_padded": data.test_padded.tolist(),
        }
        (out / f"{tag}.json").write_text(json.dumps(detail, indent=1))
    if checkpoint_dir is not None:
        ck = Path(checkpoint_dir)
        ck.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.cpu().state_dict(),
                "model": model_name,
                "model_params": model_params,
                "n_features": len(data.features),
                "window": dcfg["window"],
                "features": data.features,
            },
            ck / f"{tag}.pt",
        )
    return record
