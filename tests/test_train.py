import numpy as np
import torch

from rulbench.models import build_model
from rulbench.train import TrainConfig, count_parameters, cpu_latency_ms, fit, predict
from rulbench.utils import set_seed


def _toy(n=512, w=10, f=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, w, f)).astype(np.float32)
    y = (X[:, -1, 0] * 20 + 60).astype(np.float32)  # learnable signal
    return X, y


def test_model_output_shape():
    m = build_model("lstm", n_features=4, window=10)
    assert m(torch.zeros(3, 10, 4)).shape == (3,)


def test_fit_learns_and_restores_best():
    set_seed(0)
    X, y = _toy()
    Xv, yv = _toy(128, seed=1)
    m = build_model("lstm", n_features=4, window=10, hidden_size=16, num_layers=1)
    res = fit(
        m,
        X,
        y,
        Xv,
        yv,
        TrainConfig(lr=1e-2, batch_size=32, max_epochs=30, patience=5),
        torch.device("cpu"),
    )
    assert res.best_val_rmse < 0.5 * np.std(yv)  # clearly beats predicting the mean
    pred = predict(m, Xv, torch.device("cpu"))
    # restored weights are the best epoch's weights
    assert abs(np.sqrt(np.mean((pred - yv) ** 2)) - res.best_val_rmse) < 1e-3


def test_cost_metrics():
    m = build_model("lstm", n_features=4, window=10, hidden_size=8, num_layers=1)
    assert count_parameters(m) > 0
    assert cpu_latency_ms(m, 10, 4, runs=5) > 0
