import pytest
import torch

from rulbench.models import MODELS, build_model
from rulbench.models.tcn import TCNRegressor
from rulbench.train import count_parameters

F = 17


@pytest.mark.parametrize("name", sorted(MODELS))
@pytest.mark.parametrize("window", [20, 30, 50])
def test_output_shape(name, window):
    m = build_model(name, n_features=F, window=window).eval()
    assert m(torch.randn(4, window, F)).shape == (4,)
    assert m(torch.randn(1, window, F)).shape == (1,)  # batch=1 (latency measurement)


@pytest.mark.parametrize("name", sorted(MODELS))
def test_gradients_reach_every_parameter(name):
    m = build_model(name, n_features=F, window=30).train()
    m(torch.randn(8, 30, F)).pow(2).mean().backward()
    missing = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing


@pytest.mark.parametrize("name", sorted(MODELS))
def test_ends_in_single_linear_neuron(name):
    m = build_model(name, n_features=F, window=30)
    last = m.head[-1]
    assert isinstance(last, torch.nn.Linear) and last.out_features == 1


@pytest.mark.parametrize("name", sorted(MODELS))
def test_param_count_reasonable(name):
    n = count_parameters(build_model(name, n_features=F, window=30))
    assert 5_000 < n < 500_000


def test_tcn_is_causal_and_covers_window():
    m = TCNRegressor(F, 50).eval()
    assert m.receptive_field >= 50
    x = torch.randn(1, 50, F)
    y = x.clone()
    y[:, -1] += 10.0  # change only the last step
    z1 = m.tcn(x.transpose(1, 2))
    z2 = m.tcn(y.transpose(1, 2))
    assert torch.allclose(z1[..., :-1], z2[..., :-1])  # earlier outputs unaffected (causal)


def test_bidirectional_uses_both_directions():
    m = build_model("bilstm", n_features=F, window=30).eval()
    assert m.head[1].in_features == 2 * 64


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        build_model("resnet", n_features=F, window=30)
