"""Shared training loop: identical optimizer, loss, early stopping and batching for every model."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from rulbench.metrics import rmse


@dataclass
class TrainConfig:
    lr: float = 1e-3
    batch_size: int = 256
    weight_decay: float = 0.0  # L2 regularization (Adam weight_decay)
    max_epochs: int = 100
    patience: int = 15
    seed: int = 0


@dataclass
class TrainResult:
    best_val_rmse: float
    best_epoch: int
    epochs_run: int
    train_time_s: float
    history: list[dict] = field(default_factory=list)


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 2048):
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size]).to(device)
        out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out)


def fit(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray | None,
    y_val: np.ndarray | None,
    cfg: TrainConfig,
    device: torch.device,
    on_epoch=None,
) -> TrainResult:
    """MSE training with Adam; keeps the weights with the best validation RMSE.

    With X_val=None (final retraining on train+val) it trains exactly cfg.max_epochs epochs and
    keeps the last weights. `on_epoch(epoch, val_rmse)` is an optional hook (Optuna pruning);
    it may raise to stop.
    """
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.MSELoss()
    Xt = torch.from_numpy(X_train).to(device)
    yt = torch.from_numpy(y_train).to(device)
    gen = torch.Generator().manual_seed(cfg.seed)

    best = (float("inf"), 0, None)
    history, t0, epoch = [], time.perf_counter(), 0
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen).to(device)
        total = 0.0
        for i in range(0, len(perm), cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        train_rmse = (total / len(perm)) ** 0.5
        if X_val is None:
            history.append({"epoch": epoch, "train_rmse": train_rmse, "val_rmse": float("nan")})
            continue
        val = rmse(y_val, predict(model, X_val, device))
        history.append({"epoch": epoch, "train_rmse": train_rmse, "val_rmse": val})
        if not np.isfinite(val):
            raise FloatingPointError(f"non-finite validation RMSE at epoch {epoch}")
        if val < best[0]:
            best = (val, epoch, copy.deepcopy(model.state_dict()))
        if on_epoch is not None:
            on_epoch(epoch, val)
        if epoch - best[1] >= cfg.patience:
            break

    if X_val is None:
        return TrainResult(float("nan"), epoch, epoch, time.perf_counter() - t0, history)
    model.load_state_dict(best[2])
    return TrainResult(best[0], best[1], epoch, time.perf_counter() - t0, history)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def cpu_latency_ms(model: nn.Module, window: int, n_features: int, runs: int = 200) -> float:
    """Median single-sample (batch=1) CPU inference latency, after warm-up."""
    m = copy.deepcopy(model).cpu().eval()
    x = torch.randn(1, window, n_features)
    for _ in range(20):
        m(x)
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        m(x)
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))
