"""C-MAPSS loading and the shared preprocessing pipeline.

Every architecture goes through exactly this pipeline (see docs/decisions.md):

1. load raw train/test/RUL files,
2. piecewise-linear RUL labels (RUL_early clip),
3. fixed 14-sensor + 3-setting feature set,
4. operating-condition-wise Z-score normalization (fit on training units only),
5. sliding windows for training/validation, last window per engine for test
   (left edge-padding for engines shorter than the window).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
SETTINGS = ["os1", "os2", "os3"]
ALL_SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *SETTINGS, *ALL_SENSORS]

# Near-constant channels (within an operating condition) in every subset.
DROPPED_SENSORS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
SENSORS = [s for s in ALL_SENSORS if s not in DROPPED_SENSORS]  # 14 sensors

# Number of operating conditions per subset (Saxena et al., 2008).
N_CONDITIONS = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}


@dataclass
class RawSubset:
    name: str
    train: pd.DataFrame
    test: pd.DataFrame
    test_rul: np.ndarray  # true RUL at the last test cycle, one per test unit (sorted by unit)


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    df[["unit", "cycle"]] = df[["unit", "cycle"]].astype(int)
    return df


def load_subset(name: str, root: str | Path = "data/raw") -> RawSubset:
    if name not in SUBSETS:
        raise ValueError(f"Unknown subset {name!r}; expected one of {SUBSETS}")
    root = Path(root)
    train = _read(root / f"train_{name}.txt")
    test = _read(root / f"test_{name}.txt")
    test_rul = pd.read_csv(root / f"RUL_{name}.txt", sep=r"\s+", header=None)[0].to_numpy()
    if len(test_rul) != test["unit"].nunique():
        raise ValueError(
            f"{name}: RUL file has {len(test_rul)} rows for {test['unit'].nunique()} test units"
        )
    return RawSubset(name, train, test, test_rul.astype(float))


# --------------------------------------------------------------------------- labels


def add_train_rul(df: pd.DataFrame, rul_early: float | None) -> pd.DataFrame:
    """Piecewise-linear RUL for run-to-failure trajectories: min(T - t, rul_early)."""
    out = df.copy()
    max_cycle = out.groupby("unit")["cycle"].transform("max")
    rul = (max_cycle - out["cycle"]).astype(float)
    out["rul"] = rul if rul_early is None else rul.clip(upper=rul_early)
    return out


def add_test_rul(df: pd.DataFrame, final_rul: np.ndarray, rul_early: float | None) -> pd.DataFrame:
    """RUL at every test cycle, anchored on the official RUL at the last observed cycle."""
    out = df.copy()
    units = np.sort(out["unit"].unique())
    anchor = pd.Series(final_rul, index=units)
    last = out.groupby("unit")["cycle"].transform("max")
    rul = (out["unit"].map(anchor) + (last - out["cycle"])).astype(float)
    out["rul"] = rul if rul_early is None else rul.clip(upper=rul_early)
    return out


# ---------------------------------------------------------------------- normalization


class ConditionNormalizer:
    """Z-score per operating condition. With n_conditions=1 this is plain global Z-score.

    Conditions are found by KMeans on the three operational settings. Everything
    (cluster centres, means, stds) is fit on training data only.
    """

    def __init__(self, n_conditions: int, features: list[str], seed: int = 0):
        self.n_conditions = n_conditions
        self.features = list(features)
        self.seed = seed
        self.kmeans: KMeans | None = None
        self.mean_: np.ndarray | None = None  # (n_conditions, n_features)
        self.std_: np.ndarray | None = None

    def conditions(self, df: pd.DataFrame) -> np.ndarray:
        """Operating-condition index (0..n_conditions-1) of every row."""
        if self.n_conditions == 1 or len(df) == 0:
            return np.zeros(len(df), dtype=int)
        assert self.kmeans is not None, "call fit() first"
        return self.kmeans.predict(df[SETTINGS].to_numpy())

    def fit(self, df: pd.DataFrame) -> ConditionNormalizer:
        if self.n_conditions > 1:
            self.kmeans = KMeans(self.n_conditions, n_init=10, random_state=self.seed)
            self.kmeans.fit(df[SETTINGS].to_numpy())
        cond = self.conditions(df)
        x = df[self.features].to_numpy(dtype=float)
        self.mean_ = np.stack([x[cond == c].mean(axis=0) for c in range(self.n_conditions)])
        std = np.stack([x[cond == c].std(axis=0) for c in range(self.n_conditions)])
        self.std_ = np.where(std < 1e-8, 1.0, std)  # constant channel -> 0 after centring
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        assert self.mean_ is not None and self.std_ is not None, "call fit() first"
        out = df.copy()
        cond = self.conditions(df)
        x = df[self.features].to_numpy(dtype=float)
        out[self.features] = (x - self.mean_[cond]) / self.std_[cond]
        return out


# -------------------------------------------------------------------------- windows


def make_windows(
    df: pd.DataFrame, features: list[str], window: int, stride: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All full windows inside each unit. Label = RUL at the window's last cycle.

    Returns X (N, window, F) float32, y (N,) float32, unit id (N,) int.
    Units shorter than `window` contribute nothing.
    """
    xs, ys, us = [], [], []
    for unit, g in df.sort_values(["unit", "cycle"]).groupby("unit", sort=True):
        x = g[features].to_numpy(dtype=np.float32)
        r = g["rul"].to_numpy(dtype=np.float32)
        if len(x) < window:
            continue
        idx = np.arange(window - 1, len(x), stride)
        view = np.lib.stride_tricks.sliding_window_view(x, window, axis=0)  # (T-W+1, F, W)
        xs.append(view[idx - window + 1].transpose(0, 2, 1))
        ys.append(r[idx])
        us.append(np.full(len(idx), unit))
    if not xs:  # e.g. empty validation set when retraining on all training engines
        return (
            np.empty((0, window, len(features)), np.float32),
            np.empty(0, np.float32),
            np.empty(0, int),
        )
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(us)


def last_windows(
    df: pd.DataFrame, features: list[str], window: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Last `window` cycles of every unit; shorter units are left-padded with their first row.

    Returns X (U, window, F), y (U,) RUL at last cycle, unit ids (U,), n_padded (U,).
    """
    xs, ys, us, pads = [], [], [], []
    for unit, g in df.sort_values(["unit", "cycle"]).groupby("unit", sort=True):
        x = g[features].to_numpy(dtype=np.float32)[-window:]
        pad = window - len(x)
        if pad > 0:
            x = np.concatenate([np.repeat(x[:1], pad, axis=0), x])
        xs.append(x)
        ys.append(np.float32(g["rul"].iloc[-1]))
        us.append(unit)
        pads.append(max(pad, 0))
    return np.stack(xs), np.array(ys, dtype=np.float32), np.array(us), np.array(pads)


# ------------------------------------------------------------------------- pipeline


@dataclass
class PreparedData:
    subset: str
    features: list[str]
    X_train: np.ndarray
    y_train: np.ndarray
    u_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    u_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray  # PRIMARY: official true RUL at the last cycle (RUL file, unclipped)
    y_test_clipped: np.ndarray  # secondary: min(y_test, rul_early), for literature comparison
    u_test: np.ndarray
    test_padded: np.ndarray
    normalizer: ConditionNormalizer


def prepare(
    raw: RawSubset,
    train_units: np.ndarray,
    val_units: np.ndarray,
    window: int = 30,
    rul_early: float = 125.0,
    include_settings: bool = True,
    condition_norm: bool = True,
    seed: int = 0,
) -> PreparedData:
    """Full shared pipeline for one subset and one fixed train/val unit split."""
    if set(train_units) & set(val_units):
        raise ValueError("train and validation units overlap")

    features = [*SETTINGS, *SENSORS] if include_settings else list(SENSORS)
    # Settings are normalized globally; they define the condition, so per-condition
    # scaling would divide by ~0 noise. Sensors get the per-condition treatment.
    n_cond = N_CONDITIONS[raw.name] if condition_norm else 1

    train_all = add_train_rul(raw.train, rul_early)
    tr = train_all[train_all["unit"].isin(train_units)]
    va = train_all[train_all["unit"].isin(val_units)]
    te = add_test_rul(raw.test, raw.test_rul, None)

    sensor_norm = ConditionNormalizer(n_cond, SENSORS, seed=seed).fit(tr)
    tr, va, te = (sensor_norm.transform(d) for d in (tr, va, te))
    if include_settings:
        set_norm = ConditionNormalizer(1, SETTINGS).fit(tr)
        tr, va, te = (set_norm.transform(d) for d in (tr, va, te))

    X_tr, y_tr, u_tr = make_windows(tr, features, window)
    X_va, y_va, u_va = make_windows(va, features, window)
    X_te, y_te, u_te, pad = last_windows(te, features, window)
    y_te_clip = np.minimum(y_te, rul_early).astype(np.float32)
    return PreparedData(
        raw.name,
        features,
        X_tr,
        y_tr,
        u_tr,
        X_va,
        y_va,
        u_va,
        X_te,
        y_te,
        y_te_clip,
        u_te,
        pad,
        sensor_norm,
    )
