import torch
from torch import nn

from rulbench.models.common import regression_head


def conv_stack(in_ch: int, channels: int, n_layers: int, kernel_size: int, dropout: float):
    layers, ch = [], in_ch
    for _ in range(n_layers):
        layers += [
            nn.Conv1d(ch, channels, kernel_size, padding="same"),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Dropout(dropout),
        ]
        ch = channels
    return nn.Sequential(*layers)


class CNNRegressor(nn.Module):
    """1D convolutions over time (features as channels) + global average pooling."""

    def __init__(
        self,
        n_features: int,
        window: int,
        channels: int = 64,
        n_layers: int = 3,
        kernel_size: int = 5,
        dropout: float = 0.2,
        head_size: int = 32,
    ):
        super().__init__()
        self.conv = conv_stack(n_features, channels, n_layers, kernel_size, dropout)
        self.head = regression_head(channels, head_size, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.conv(x.transpose(1, 2))  # (B, C, W)
        return self.head(z.mean(dim=-1)).squeeze(-1)
