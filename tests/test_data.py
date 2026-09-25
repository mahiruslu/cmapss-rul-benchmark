from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rulbench.data import (
    COLUMNS,
    SENSORS,
    SETTINGS,
    ConditionNormalizer,
    RawSubset,
    add_test_rul,
    add_train_rul,
    last_windows,
    load_subset,
    make_windows,
    prepare,
)
from rulbench.splits import get_split, split_units

RAW = Path("data/raw")
HAS_DATA = (RAW / "train_FD001.txt").exists()


def toy_frame(lengths: dict[int, int], seed: int = 0, n_conditions: int = 1) -> pd.DataFrame:
    """Synthetic C-MAPSS-shaped frame: unit -> number of cycles."""
    rng = np.random.default_rng(seed)
    rows = []
    for unit, n in lengths.items():
        for t in range(1, n + 1):
            cond = rng.integers(n_conditions)
            settings = [cond * 10.0, cond * 0.1, 100.0 - cond]
            rows.append([unit, t, *settings, *(rng.normal(cond * 5, 1, 21))])
    return pd.DataFrame(rows, columns=COLUMNS)


# ------------------------------------------------------------------ labels


def test_train_rul_piecewise():
    df = add_train_rul(toy_frame({1: 200}), rul_early=125)
    assert df["rul"].iloc[-1] == 0
    assert df["rul"].max() == 125
    assert (np.diff(df["rul"].to_numpy()) <= 0).all()
    tail = df[df["rul"] < 125]
    assert (np.diff(tail["rul"].to_numpy()) == -1).all()


def test_train_rul_unclipped():
    df = add_train_rul(toy_frame({1: 50}), rul_early=None)
    assert df["rul"].iloc[0] == 49


def test_test_rul_anchored_on_file():
    df = add_test_rul(toy_frame({1: 10, 2: 20}), np.array([7.0, 200.0]), rul_early=None)
    last = df.groupby("unit").tail(1)["rul"].to_numpy()
    assert np.array_equal(last, [7.0, 200.0])
    assert df[df["unit"] == 1]["rul"].iloc[0] == 7 + 9
    clipped = add_test_rul(toy_frame({1: 10, 2: 20}), np.array([7.0, 200.0]), rul_early=125)
    assert clipped.groupby("unit").tail(1)["rul"].max() == 125


# ----------------------------------------------------------------- splits


def test_split_disjoint_complete_deterministic():
    units = np.arange(1, 101)
    tr, va = split_units(units, 0.2, seed=3)
    assert len(va) == 20 and len(tr) == 80
    assert not set(tr) & set(va)
    assert np.array_equal(np.union1d(tr, va), units)
    tr2, va2 = split_units(units, 0.2, seed=3)
    assert np.array_equal(va, va2)


def test_get_split_persists(tmp_path):
    units = np.arange(1, 51)
    tr, va = get_split("FD001", units, seed=0, root=tmp_path)
    tr2, va2 = get_split("FD001", units, seed=0, root=tmp_path)
    assert np.array_equal(va, va2) and np.array_equal(tr, tr2)
    with pytest.raises(ValueError):
        get_split("FD001", np.arange(1, 60), seed=0, root=tmp_path)


# ------------------------------------------------------------ normalization


def test_normalizer_uses_train_only():
    """Leakage check: stats depend only on training rows."""
    train = toy_frame({1: 100, 2: 100}, seed=1)
    other = toy_frame({3: 100}, seed=2)
    other[SENSORS] += 1000.0  # wildly different data must not move the stats
    n1 = ConditionNormalizer(1, SENSORS).fit(train)
    n2 = ConditionNormalizer(1, SENSORS).fit(train)
    n2.transform(other)
    assert np.allclose(n1.mean_, train[SENSORS].mean().to_numpy())
    assert np.allclose(n1.mean_, n2.mean_) and np.allclose(n1.std_, n2.std_)


def test_condition_normalizer_removes_regime_offset():
    df = toy_frame({1: 600}, n_conditions=6)
    norm = ConditionNormalizer(6, SENSORS).fit(df)
    out = norm.transform(df)
    cond = norm.conditions(df)
    for c in range(6):
        m = out.loc[cond == c, SENSORS].mean()
        assert np.allclose(m, 0, atol=1e-6)


def test_constant_channel_does_not_explode():
    df = toy_frame({1: 50})
    df["s2"] = 3.0
    out = ConditionNormalizer(1, SENSORS).fit(df).transform(df)
    assert np.isfinite(out[SENSORS].to_numpy()).all()
    assert (out["s2"] == 0).all()


# ------------------------------------------------------------------ windows


def test_make_windows_shapes_and_labels():
    df = add_train_rul(toy_frame({1: 40, 2: 35, 3: 20}), rul_early=None)
    X, y, u = make_windows(df, SENSORS, window=30)
    assert X.shape == ((40 - 29) + (35 - 29), 30, len(SENSORS))
    assert 3 not in u  # too short, skipped
    first = df[df["unit"] == 1]
    assert np.allclose(X[0], first[SENSORS].to_numpy()[:30])
    assert y[0] == first["rul"].iloc[29]
    assert y[u == 1][-1] == 0


def test_windows_never_cross_units():
    df = add_train_rul(toy_frame({1: 31, 2: 31}), rul_early=None)
    df.loc[df["unit"] == 2, SENSORS] = 999.0
    X, _, u = make_windows(df, SENSORS, window=30)
    assert (X[u == 1] != 999.0).all() and (X[u == 2] == 999.0).all()


def test_last_windows_pads_short_units():
    df = add_test_rul(toy_frame({1: 50, 2: 19}), np.array([10.0, 60.0]), rul_early=None)
    X, y, u, pad = last_windows(df, SENSORS, window=30)
    assert X.shape == (2, 30, len(SENSORS))
    assert list(pad) == [0, 11]
    short = df[df["unit"] == 2][SENSORS].to_numpy()
    assert np.allclose(X[1, :11], short[0]) and np.allclose(X[1, 11:], short)
    assert list(y) == [10.0, 60.0]


# --------------------------------------------------------------- pipeline


def _raw_toy(n_conditions: int, name: str) -> RawSubset:
    train = toy_frame({i: 200 for i in range(1, 21)}, n_conditions=n_conditions)
    test = toy_frame({i: 25 + 3 * i for i in range(1, 6)}, seed=9, n_conditions=n_conditions)
    return RawSubset(name, train, test, np.array([10.0, 20, 30, 150, 50]))


@pytest.mark.parametrize("name,k", [("FD001", 1), ("FD004", 6)])
def test_prepare_end_to_end(name, k):
    raw = _raw_toy(k, name)
    tr_u, va_u = split_units(raw.train["unit"].unique(), 0.2, seed=0)
    d = prepare(raw, tr_u, va_u, window=30)
    assert d.X_train.shape[1:] == (30, len(SETTINGS) + len(SENSORS))
    assert set(np.unique(d.u_train)) == set(tr_u) and set(np.unique(d.u_val)) == set(va_u)
    assert d.X_test.shape[0] == 5 and d.y_test.max() == 150  # official RUL, unclipped
    assert d.y_test_clipped.max() == 125
    assert d.y_train.max() == 125
    assert np.isfinite(d.X_train).all() and np.isfinite(d.X_test).all()


def test_prepare_rejects_overlap():
    raw = _raw_toy(1, "FD001")
    with pytest.raises(ValueError):
        prepare(raw, np.array([1, 2, 3]), np.array([3, 4]))


# ------------------------------------------------------------- real data


@pytest.mark.skipif(not HAS_DATA, reason="C-MAPSS not downloaded")
@pytest.mark.parametrize(
    "name,n_test", [("FD001", 100), ("FD002", 259), ("FD003", 100), ("FD004", 248)]
)
def test_real_subsets(name, n_test, tmp_path):
    raw = load_subset(name, RAW)
    tr_u, va_u = get_split(name, raw.train["unit"].unique(), root=tmp_path)
    d = prepare(raw, tr_u, va_u, window=30)
    assert d.X_test.shape == (n_test, 30, 17)
    assert np.array_equal(d.y_test, raw.test_rul.astype(np.float32))
    assert np.array_equal(d.y_test_clipped, np.minimum(raw.test_rul, 125).astype(np.float32))
    assert np.isfinite(d.X_train).all()
    # training sensors are ~standardized per condition
    assert abs(d.X_train[..., 3:].mean()) < 0.2
