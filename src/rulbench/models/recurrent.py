import torch
from torch import nn

from rulbench.models.common import regression_head


class RNNRegressor(nn.Module):
    """LSTM / GRU, uni- or bidirectional. Uses the final hidden state of the top layer
    (both directions concatenated when bidirectional)."""

    def __init__(
        self,
        n_features: int,
        window: int,
        cell: str = "lstm",
        bidirectional: bool = False,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        head_size: int = 32,
    ):
        super().__init__()
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn_cls(
            n_features,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.n_dirs = 2 if bidirectional else 1
        self.head = regression_head(hidden_size * self.n_dirs, head_size, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h = self.rnn(x)
        if isinstance(h, tuple):  # LSTM returns (h_n, c_n)
            h = h[0]
        top = h[-self.n_dirs :]  # (n_dirs, B, H): top layer, every direction
        return self.head(torch.cat(list(top), dim=-1)).squeeze(-1)


class LSTMRegressor(RNNRegressor):
    def __init__(self, n_features: int, window: int, **kw):
        super().__init__(n_features, window, cell="lstm", bidirectional=False, **kw)


class BiLSTMRegressor(RNNRegressor):
    def __init__(self, n_features: int, window: int, **kw):
        super().__init__(n_features, window, cell="lstm", bidirectional=True, **kw)


class GRURegressor(RNNRegressor):
    def __init__(self, n_features: int, window: int, **kw):
        super().__init__(n_features, window, cell="gru", bidirectional=False, **kw)
