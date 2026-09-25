"""Quick sanity check of the environment: `uv run python scripts/check_env.py`."""

import platform

import mlflow
import numpy as np
import optuna
import pandas as pd
import torch

from rulbench.utils import get_device

print(f"Python   : {platform.python_version()}")
print(f"PyTorch  : {torch.__version__}")
print(f"NumPy    : {np.__version__}")
print(f"Pandas   : {pd.__version__}")
print(f"Optuna   : {optuna.__version__}")
print(f"MLflow   : {mlflow.__version__}")
print(f"CUDA     : {torch.cuda.is_available()}")
print(f"MPS      : {torch.backends.mps.is_available()}")
device = get_device()
x = torch.randn(64, 30, 17, device=device)
print(f"Device   : {device}  -> tensor op OK: {tuple((x @ x.transpose(1, 2)).shape)}")
