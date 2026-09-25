"""Engine-wise train/validation splits.

A unit (engine) belongs to exactly one split; windows are never split randomly.
The split is fixed per subset (one `split_seed`) and shared by every architecture
and every training seed, so all models see identical data.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SPLIT_DIR = Path("configs/splits")


def split_units(
    units: np.ndarray, val_fraction: float = 0.2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    units = np.unique(units)
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be in (0, 1)")
    n_val = max(1, round(len(units) * val_fraction))
    rng = np.random.default_rng(seed)
    val = np.sort(rng.choice(units, size=n_val, replace=False))
    train = np.setdiff1d(units, val)
    return train, val


def split_path(subset: str, seed: int, root: Path = SPLIT_DIR) -> Path:
    return Path(root) / f"{subset}_seed{seed}.json"


def save_split(
    subset: str, seed: int, train: np.ndarray, val: np.ndarray, root: Path = SPLIT_DIR
) -> Path:
    path = split_path(subset, seed, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "subset": subset,
        "seed": seed,
        "train_units": [int(u) for u in train],
        "val_units": [int(u) for u in val],
    }
    path.write_text(json.dumps(payload, indent=1) + "\n")
    return path


def load_split(subset: str, seed: int, root: Path = SPLIT_DIR) -> tuple[np.ndarray, np.ndarray]:
    payload = json.loads(split_path(subset, seed, root).read_text())
    return np.array(payload["train_units"]), np.array(payload["val_units"])


def get_split(
    subset: str, units: np.ndarray, val_fraction: float = 0.2, seed: int = 0, root: Path = SPLIT_DIR
) -> tuple[np.ndarray, np.ndarray]:
    """Load the saved split if it exists, otherwise create and save it."""
    if split_path(subset, seed, root).exists():
        train, val = load_split(subset, seed, root)
        if not np.array_equal(np.union1d(train, val), np.unique(units)):
            raise ValueError(f"Saved split for {subset} does not match the data's units")
        return train, val
    train, val = split_units(units, val_fraction, seed)
    save_split(subset, seed, train, val, root)
    return train, val
