"""Model zoo: CNN, LSTM, Bi-LSTM, GRU, TCN, CNN-LSTM, Transformer.

Every model maps (batch, window, n_features) -> (batch,) RUL with a single linear output neuron.
"""

from rulbench.models.lstm import LSTMRegressor

MODELS = {
    "lstm": LSTMRegressor,
}


def build_model(name: str, n_features: int, window: int, **params):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}; available: {sorted(MODELS)}")
    return MODELS[name](n_features=n_features, window=window, **params)
