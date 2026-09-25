"""Evaluation metrics shared by every architecture."""

from __future__ import annotations

import numpy as np


def _arrays(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(y_pred, dtype=np.float64).ravel()
    if t.shape != p.shape:
        raise ValueError(f"shape mismatch: {t.shape} vs {p.shape}")
    return t, p


def rmse(y_true, y_pred) -> float:
    t, p = _arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((p - t) ** 2)))


def mae(y_true, y_pred) -> float:
    t, p = _arrays(y_true, y_pred)
    return float(np.mean(np.abs(p - t)))


def r2(y_true, y_pred) -> float:
    t, p = _arrays(y_true, y_pred)
    ss_tot = np.sum((t - t.mean()) ** 2)
    return float(1.0 - np.sum((p - t) ** 2) / ss_tot) if ss_tot > 0 else float("nan")


def phm_score_terms(y_true, y_pred) -> np.ndarray:
    """Per-sample PHM08 asymmetric score (Saxena et al., 2008), d = pred - true.

    Late predictions (d > 0) are penalized harder: exp(d/10) - 1, early ones exp(-d/13) - 1.
    """
    t, p = _arrays(y_true, y_pred)
    d = p - t
    return np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)


def phm_score(y_true, y_pred) -> float:
    """Summed PHM08 score. Scales with the number of engines: compare within a subset only."""
    return float(phm_score_terms(y_true, y_pred).sum())


def evaluate(y_true, y_pred) -> dict[str, float]:
    terms = phm_score_terms(y_true, y_pred)
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "r2": r2(y_true, y_pred),
        "score": float(terms.sum()),
        "score_mean": float(terms.mean()),
    }
