import torch
from torch import nn
from torch.nn import functional as F

from rulbench.models.common import regression_head


class TemporalBlock(nn.Module):
    """Two dilated causal convolutions with a residual connection (Bai et al., 2018)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation  # left padding only -> causal
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, dilation=dilation)
        self.drop = nn.Dropout(dropout)
        self.down = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.drop(F.relu(self.conv1(F.pad(x, (self.pad, 0)))))
        y = self.drop(F.relu(self.conv2(F.pad(y, (self.pad, 0)))))
        return F.relu(y + self.down(x))


class TCNRegressor(nn.Module):
    """Stack of temporal blocks with dilations 1, 2, 4, ...; prediction from the last time step."""

    def __init__(
        self,
        n_features: int,
        window: int,
        channels: int = 32,
        n_levels: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.2,
        head_size: int = 32,
    ):
        super().__init__()
        blocks, ch = [], n_features
        for i in range(n_levels):
            blocks.append(TemporalBlock(ch, channels, kernel_size, 2**i, dropout))
            ch = channels
        self.tcn = nn.Sequential(*blocks)
        self.receptive_field = 1 + 2 * (kernel_size - 1) * (2**n_levels - 1)
        self.head = regression_head(channels, head_size, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.tcn(x.transpose(1, 2))  # (B, C, W)
        return self.head(z[:, :, -1]).squeeze(-1)
