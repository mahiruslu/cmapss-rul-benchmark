import math

import numpy as np
import pytest
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from rulbench.metrics import evaluate, mae, phm_score, phm_score_terms, r2, rmse


def test_perfect_prediction():
    y = np.array([10.0, 50.0, 125.0])
    m = evaluate(y, y)
    assert m["rmse"] == 0 and m["mae"] == 0 and m["r2"] == 1 and m["score"] == 0


def test_matches_sklearn():
    rng = np.random.default_rng(0)
    t = rng.uniform(0, 125, 200)
    p = t + rng.normal(0, 15, 200)
    assert rmse(t, p) == pytest.approx(math.sqrt(mean_squared_error(t, p)))
    assert mae(t, p) == pytest.approx(mean_absolute_error(t, p))
    assert r2(t, p) == pytest.approx(r2_score(t, p))


def test_phm_score_known_values():
    # late by 10 -> e^1 - 1 ; early by 13 -> e^1 - 1
    assert phm_score([50.0], [60.0]) == pytest.approx(math.e - 1)
    assert phm_score([50.0], [37.0]) == pytest.approx(math.e - 1)


def test_phm_score_penalizes_late_more():
    late = phm_score_terms([50.0], [70.0])[0]
    early = phm_score_terms([50.0], [30.0])[0]
    assert late > early > 0


def test_score_is_sum_and_mean():
    t, p = np.array([10.0, 20.0, 30.0]), np.array([15.0, 18.0, 30.0])
    m = evaluate(t, p)
    assert m["score"] == pytest.approx(3 * m["score_mean"])


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        rmse([1.0, 2.0], [1.0])
