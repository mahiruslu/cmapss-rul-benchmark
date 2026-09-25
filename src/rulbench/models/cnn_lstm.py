import torch
from torch import nn

from rulbench.models.cnn import conv_stack
from rulbench.models.common import regression_head


class CNNLSTMRegressor(nn.Module):
    """Convolutional feature extractor (local patterns) followed by an LSTM (long-range)."""

    def __init__(
        self,
        n_features: int,
        window: int,
        channels: int = 32,
        n_conv_layers: int = 2,
        kernel_size: int = 5,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2,
        head_size: int = 32,
    ):
        super().__init__()
        self.conv = conv_stack(n_features, channels, n_conv_layers, kernel_size, dropout)
        self.lstm = nn.LSTM(
            channels,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = regression_head(hidden_size, head_size, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)  # (B, W, C)
        _, (h, _) = self.lstm(z)
        return self.head(h[-1]).squeeze(-1)
