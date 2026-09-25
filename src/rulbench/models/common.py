from torch import nn


def regression_head(in_features: int, head_size: int, dropout: float) -> nn.Sequential:
    """Shared head for every architecture: dropout -> FC -> ReLU -> single linear neuron."""
    return nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, head_size),
        nn.ReLU(),
        nn.Linear(head_size, 1),
    )
