"""Reproducibility and device helpers."""

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Fix all RNGs so a run can be reproduced exactly."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """CUDA (Colab/HPC) > MPS (Apple Silicon) > CPU. Override with RULBENCH_DEVICE=cpu|mps|cuda."""
    forced = os.environ.get("RULBENCH_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
