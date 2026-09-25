import torch

from rulbench.utils import get_device, set_seed


def test_seed_is_reproducible():
    set_seed(42)
    a = torch.randn(5)
    set_seed(42)
    b = torch.randn(5)
    assert torch.equal(a, b)


def test_device_available():
    assert get_device().type in {"cuda", "mps", "cpu"}
