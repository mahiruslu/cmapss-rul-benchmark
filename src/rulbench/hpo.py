"""WP-4: equal-budget Bayesian hyperparameter optimisation (Optuna TPE) and final retraining.

One Optuna study per (architecture, subset), each in its own SQLite file so several worker
processes can run in parallel and every study can be resumed. All architectures get the same
budget (n_trials), the same shared search space and the same pruner; only the structural part of
the space is architecture specific.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import mlflow
import numpy as np
import optuna
import torch

from rulbench.data import PreparedData, load_subset, prepare
from rulbench.experiment import git_commit, load_data_config, prepare_subset
from rulbench.metrics import evaluate
from rulbench.models import build_model
from rulbench.splits import get_split
from rulbench.train import TrainConfig, count_parameters, cpu_latency_ms, fit, predict
from rulbench.utils import get_device, set_seed

HPO_DIR = Path("results/hpo")
FINAL_DIR = Path("results/final")
N_TRIALS = 50
HPO_SEED = 0
FINAL_SEEDS = (0, 1, 2)

# ------------------------------------------------------------------------- search space


def shared_space(trial: optuna.Trial) -> dict:
    """Identical for every architecture (thesis proposal, Section 4.6)."""
    return {
        "lr": trial.suggest_float("lr", 1e-5, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128, 256]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
    }


def structural_space(trial: optuna.Trial, model: str) -> dict:
    """Architecture-specific structural hyperparameters."""
    if model == "cnn":
        return {
            "channels": trial.suggest_categorical("channels", [32, 64, 128]),
            "n_layers": trial.suggest_int("n_layers", 1, 4),
            "kernel_size": trial.suggest_categorical("kernel_size", [3, 5, 7]),
        }
    if model in ("lstm", "bilstm", "gru"):
        return {
            "hidden_size": trial.suggest_categorical("hidden_size", [32, 64, 128]),
            "num_layers": trial.suggest_int("num_layers", 1, 3),
        }
    if model == "tcn":
        return {
            "channels": trial.suggest_categorical("channels", [16, 32, 64]),
            "n_levels": trial.suggest_int("n_levels", 3, 5),
            "kernel_size": trial.suggest_categorical("kernel_size", [2, 3, 5]),
        }
    if model == "cnn_lstm":
        return {
            "channels": trial.suggest_categorical("channels", [16, 32, 64]),
            "n_conv_layers": trial.suggest_int("n_conv_layers", 1, 3),
            "kernel_size": trial.suggest_categorical("kernel_size", [3, 5]),
            "hidden_size": trial.suggest_categorical("hidden_size", [32, 64, 128]),
            "num_layers": trial.suggest_int("num_layers", 1, 2),
        }
    if model == "transformer":
        return {
            "d_model": trial.suggest_categorical("d_model", [32, 64, 128]),
            "n_heads": trial.suggest_categorical("n_heads", [2, 4, 8]),
            "num_layers": trial.suggest_int("num_layers", 1, 4),
            "dim_feedforward": trial.suggest_categorical("dim_feedforward", [64, 128, 256]),
        }
    raise ValueError(model)


def split_params(params: dict) -> tuple[dict, dict]:
    """Optuna's flat params -> (train config kwargs, model kwargs). Dropout feeds the model."""
    train_keys = {"lr", "batch_size", "weight_decay"}
    tr = {k: v for k, v in params.items() if k in train_keys}
    mp = {k: v for k, v in params.items() if k not in train_keys}
    return tr, mp


# ------------------------------------------------------------------------------ studies


def study_name(model: str, subset: str) -> str:
    return f"{model}_{subset}"


def storage_url(model: str, subset: str, root: Path = HPO_DIR) -> str:
    db = root / "db" / f"{study_name(model, subset)}.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db}"


def make_study(model: str, subset: str, root: Path = HPO_DIR) -> optuna.Study:
    return optuna.create_study(
        study_name=study_name(model, subset),
        storage=storage_url(model, subset, root),
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=HPO_SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10),
        load_if_exists=True,
    )


def finished_trials(study: optuna.Study) -> int:
    """Trials that count towards the budget (stale, interrupted trials do not)."""
    done = {
        optuna.trial.TrialState.COMPLETE,
        optuna.trial.TrialState.PRUNED,
        optuna.trial.TrialState.FAIL,
    }
    return sum(t.state in done and not t.user_attrs.get("stale") for t in study.trials)


def close_stale_trials(study: optuna.Study) -> int:
    """Mark trials left RUNNING by an interrupted worker as FAIL (excluded from the budget).

    Safe because a study is only ever run by the single worker holding its claim file.
    """
    n = 0
    for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
        study._storage.set_trial_user_attr(t._trial_id, "stale", True)
        study._storage.set_trial_state_values(t._trial_id, optuna.trial.TrialState.FAIL)
        n += 1
    return n


def claim(model: str, subset: str, root: Path = HPO_DIR) -> bool:
    """Atomically claim a study for this worker (dynamic work queue across processes)."""
    d = root / "claims"
    d.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(d / f"{study_name(model, subset)}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.getpid()}\n".encode())
    os.close(fd)
    return True


def release(model: str, subset: str, root: Path = HPO_DIR) -> None:
    (root / "claims" / f"{study_name(model, subset)}.lock").unlink(missing_ok=True)


class WorkerResourceError(RuntimeError):
    """Device ran out of memory; the worker must restart. Never counted as a trial result."""


def is_resource_error(e: BaseException) -> bool:
    msg = str(e).lower()
    return "out of memory" in msg or "mps backend" in msg and "alloc" in msg


def release_device_memory(device: torch.device) -> None:
    import gc

    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def objective_factory(
    model: str,
    data: PreparedData,
    max_epochs: int,
    patience: int,
    device: torch.device,
    log_mlflow: bool = True,
):
    def objective(trial: optuna.Trial) -> float:
        params = {**shared_space(trial), **structural_space(trial, model)}
        tr, mp = split_params(params)
        set_seed(HPO_SEED)
        net = build_model(model, n_features=len(data.features), window=data.X_train.shape[1], **mp)
        cfg = TrainConfig(max_epochs=max_epochs, patience=patience, seed=HPO_SEED, **tr)
        trial.set_user_attr("params_count", count_parameters(net))
        trial.set_user_attr("device", str(device))

        def on_epoch(epoch: int, val: float) -> None:
            trial.report(val, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        t0 = time.perf_counter()
        state, value, best_epoch = "COMPLETE", math.nan, 0
        try:
            res = fit(
                net, data.X_train, data.y_train, data.X_val, data.y_val, cfg, device, on_epoch
            )
            value, best_epoch = res.best_val_rmse, res.best_epoch
            trial.set_user_attr("best_epoch", best_epoch)
            trial.set_user_attr("epochs_run", res.epochs_run)
            return value
        except optuna.TrialPruned:
            state = "PRUNED"
            raise
        except (FloatingPointError, RuntimeError) as e:
            trial.set_user_attr("error", str(e)[:200])
            if is_resource_error(e):
                # Not a property of the configuration: exclude from the budget and stop this
                # worker so the device memory is released; the trial is re-run after restart.
                state = "FAIL"
                trial.set_user_attr("stale", True)
                raise WorkerResourceError(str(e)[:200]) from e
            # genuinely diverged / numerically unstable configuration: counts as a bad trial
            state = "FAIL"
            raise optuna.TrialPruned() from e
        finally:
            trial.set_user_attr("train_time_s", time.perf_counter() - t0)
            del net
            release_device_memory(device)
            if log_mlflow:
                mlflow.set_experiment("hpo")
                with mlflow.start_run(run_name=f"{trial.study.study_name}_t{trial.number}"):
                    mlflow.log_params(
                        {
                            "study": trial.study.study_name,
                            "trial": trial.number,
                            "state": state,
                            **params,
                        }
                    )
                    if not math.isnan(value):
                        mlflow.log_metrics({"best_val_rmse": value, "best_epoch": best_epoch})

    return objective


def run_study(
    model: str,
    subset: str,
    n_trials: int = N_TRIALS,
    max_epochs: int = 100,
    patience: int = 15,
    root: Path = HPO_DIR,
    log_mlflow: bool = False,
) -> optuna.Study:
    """Run (or resume) one study until it has n_trials finished trials."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = make_study(model, subset, root)
    close_stale_trials(study)
    todo = n_trials - finished_trials(study)
    if todo > 0:
        data = prepare_subset(subset, load_data_config())
        study.optimize(
            objective_factory(model, data, max_epochs, patience, get_device(), log_mlflow),
            n_trials=todo,
            gc_after_trial=True,
        )
    export_study(study, root)
    return study


def export_study(study: optuna.Study, root: Path = HPO_DIR) -> dict:
    """Trial table (CSV) and best configuration (JSON) for the repository."""
    (root / "trials").mkdir(parents=True, exist_ok=True)
    (root / "best").mkdir(parents=True, exist_ok=True)
    df = study.trials_dataframe(attrs=("number", "value", "state", "params", "user_attrs"))
    df.to_csv(root / "trials" / f"{study.study_name}.csv", index=False)
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not complete:
        return {}
    best = min(complete, key=lambda t: t.value)
    out = {
        "study": study.study_name,
        "best_trial": best.number,
        "best_val_rmse": best.value,
        "params": best.params,
        "best_epoch": best.user_attrs.get("best_epoch"),
        "params_count": best.user_attrs.get("params_count"),
        "n_trials": finished_trials(study),
        "n_complete": len(complete),
        "n_pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
    }
    (root / "best" / f"{study.study_name}.json").write_text(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------------ final training


def prepare_full(subset: str, dcfg: dict) -> PreparedData:
    """All training engines (train + validation) for the final retraining; test unchanged."""
    raw = load_subset(subset, dcfg["root"])
    tr_u, va_u = get_split(
        subset, raw.train["unit"].unique(), dcfg["split"]["val_fraction"], dcfg["split"]["seed"]
    )
    return prepare(
        raw,
        np.union1d(tr_u, va_u),
        np.array([], dtype=int),
        window=dcfg["window"],
        rul_early=dcfg["rul_early"],
        include_settings=dcfg["include_settings"],
        condition_norm=dcfg["condition_norm"],
    )


def final_run(
    model: str,
    subset: str,
    seed: int,
    best: dict,
    data: PreparedData,
    dcfg: dict,
    out: Path = FINAL_DIR,
    ckpt: Path = Path("checkpoints/final"),
    protocol: str = "es",
) -> dict:
    """Train the best HPO configuration with one seed and evaluate once on the test set.

    protocol="es" (main result, decided 2026-11-13): training engines only, early stopping on the
    fixed validation engines (max 100 epochs, patience 15), i.e. exactly the HPO training regime.
    `data` must then be the train/val split (prepare_subset).
    protocol="retrain" (proposal wording, ablation A6): train+val engines, fixed best_epoch epochs,
    no validation. `data` must then be prepare_full().
    """
    tr, mp = split_params(best["params"])
    set_seed(seed)
    device = get_device()
    net = build_model(model, n_features=len(data.features), window=dcfg["window"], **mp)
    if protocol == "es":
        if len(data.X_val) == 0:
            raise ValueError("protocol 'es' needs a validation split (use prepare_subset)")
        cfg = TrainConfig(max_epochs=100, patience=15, seed=seed, **tr)
        val = (data.X_val, data.y_val)
    elif protocol == "retrain":
        epochs = int(best["best_epoch"])
        cfg = TrainConfig(max_epochs=epochs, patience=epochs + 1, seed=seed, **tr)
        val = (None, None)
    else:
        raise ValueError(protocol)
    tag = f"{model}_{subset}_s{seed}"
    mlflow.set_experiment("final" if protocol == "es" else "final_retrain")
    with mlflow.start_run(run_name=tag):
        mlflow.log_params(
            {
                "model": model,
                "subset": subset,
                "seed": seed,
                "git": git_commit(),
                "device": str(device),
                "protocol": protocol,
                **best["params"],
            }
        )
        res = fit(net, data.X_train, data.y_train, *val, cfg, device)
        pred = predict(net, data.X_test, device)
        test, test_clip = evaluate(data.y_test, pred), evaluate(data.y_test_clipped, pred)
        cost = {
            "params": count_parameters(net),
            "train_time_s": res.train_time_s,
            "latency_ms_cpu_b1": cpu_latency_ms(net, dcfg["window"], len(data.features)),
            "epochs": res.best_epoch if protocol == "es" else res.epochs_run,
            "epochs_run": res.epochs_run,
            "best_val_rmse": res.best_val_rmse,
        }
        mlflow.log_metrics(
            {
                **{f"test_{k}": v for k, v in test.items()},
                **{f"test_clipped_{k}": v for k, v in test_clip.items()},
                **cost,
            }
        )
    record = {
        "model": model,
        "subset": subset,
        "seed": seed,
        "protocol": protocol,
        "device": str(device),
        "git": git_commit(),
        **{f"test_{k}": v for k, v in test.items()},
        **{f"test_clipped_{k}": v for k, v in test_clip.items()},
        **cost,
    }
    (out / "runs").mkdir(parents=True, exist_ok=True)
    detail = {
        **record,
        "best": best,
        "train_config": asdict(cfg),
        "history": res.history,
        "test_units": data.u_test.tolist(),
        "test_true": data.y_test.tolist(),
        "test_pred": np.round(pred, 4).tolist(),
        "test_padded": data.test_padded.tolist(),
    }
    (out / "runs" / f"{tag}.json").write_text(json.dumps(detail, indent=1))
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": net.cpu().state_dict(),
            "model": model,
            "model_params": mp,
            "features": data.features,
            "window": dcfg["window"],
        },
        ckpt / f"{tag}.pt",
    )
    return record
