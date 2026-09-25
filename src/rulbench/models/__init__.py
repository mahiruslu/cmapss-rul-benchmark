"""Model zoo: CNN, LSTM, Bi-LSTM, GRU, TCN, CNN-LSTM, Transformer.

Every model maps (batch, window, n_features) -> (batch,) RUL and ends in the same regression
head (dropout -> FC -> ReLU -> single linear neuron), so only the feature extractor differs.
"""

from rulbench.models.cnn import CNNRegressor
from rulbench.models.cnn_lstm import CNNLSTMRegressor
from rulbench.models.recurrent import BiLSTMRegressor, GRURegressor, LSTMRegressor
from rulbench.models.tcn import TCNRegressor
from rulbench.models.transformer import TransformerRegressor

MODELS = {
    "cnn": CNNRegressor,
    "lstm": LSTMRegressor,
    "bilstm": BiLSTMRegressor,
    "gru": GRURegressor,
    "tcn": TCNRegressor,
    "cnn_lstm": CNNLSTMRegressor,
    "transformer": TransformerRegressor,
}


def build_model(name: str, n_features: int, window: int, **params):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}; available: {sorted(MODELS)}")
    return MODELS[name](n_features=n_features, window=window, **params)
