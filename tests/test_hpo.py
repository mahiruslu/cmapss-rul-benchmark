import numpy as np
import optuna
import pytest
import torch

from rulbench.data import RawSubset, prepare
from rulbench.hpo import objective_factory, shared_space, split_params, structural_space
from rulbench.models import MODELS, build_model
from rulbench.splits import split_units
from rulbench.train import TrainConfig, fit
from tests.test_data import toy_frame


@pytest.mark.parametrize("name", sorted(MODELS))
def test_every_point_of_the_space_builds_a_working_model(name):
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))
    for _ in range(15):
        trial = study.ask()
        params = {**shared_space(trial), **structural_space(trial, name)}
        tr, mp = split_params(params)
        assert set(tr) == {"lr", "batch_size", "weight_decay"} and "dropout" in mp
        m = build_model(name, n_features=14, window=30, **mp).eval()
        assert m(torch.randn(2, 30, 14)).shape == (2,)
        study.tell(trial, 0.0)


def test_objective_runs_and_reports_best_epoch():
    raw = RawSubset(
        "FD001",
        toy_frame({i: 160 for i in range(1, 13)}),
        toy_frame({i: 40 for i in range(1, 4)}, seed=9),
        np.array([10.0, 20.0, 30.0]),
    )
    tr_u, va_u = split_units(raw.train["unit"].unique(), 0.25, seed=0)
    data = prepare(raw, tr_u, va_u, window=30, include_settings=False)
    study = optuna.create_study()
    study.optimize(
        objective_factory(
            "gru", data, max_epochs=2, patience=2, device=torch.device("cpu"), log_mlflow=False
        ),
        n_trials=2,
    )
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    assert done and all("best_epoch" in t.user_attrs for t in done)


def test_fit_without_validation_trains_fixed_epochs():
    X = np.random.default_rng(0).normal(size=(64, 10, 4)).astype(np.float32)
    y = X[:, -1, 0].astype(np.float32)
    m = build_model("lstm", n_features=4, window=10, hidden_size=8, num_layers=1)
    res = fit(
        m,
        X,
        y,
        None,
        None,
        TrainConfig(max_epochs=3, patience=1, batch_size=16),
        torch.device("cpu"),
    )
    assert res.epochs_run == 3 and len(res.history) == 3


def test_claims_are_exclusive(tmp_path):
    from rulbench.hpo import claim, release

    assert claim("gru", "FD001", tmp_path)
    assert not claim("gru", "FD001", tmp_path)
    release("gru", "FD001", tmp_path)
    assert claim("gru", "FD001", tmp_path)


def test_stale_running_trials_do_not_use_budget(tmp_path):
    from rulbench.hpo import close_stale_trials, finished_trials, make_study

    st = make_study("gru", "FD001", tmp_path)
    st.ask()  # left RUNNING, as after a killed worker
    t = st.ask()
    st.tell(t, 1.0)
    assert finished_trials(st) == 1
    assert close_stale_trials(st) == 1
    assert finished_trials(st) == 1
    assert sum(x.state.name == "FAIL" for x in st.trials) == 1


def test_out_of_memory_is_not_counted_and_stops_worker(monkeypatch, tmp_path):
    import rulbench.hpo as hpo

    raw = RawSubset(
        "FD001",
        toy_frame({i: 160 for i in range(1, 9)}),
        toy_frame({i: 40 for i in range(1, 3)}, seed=9),
        np.array([10.0, 20.0]),
    )
    tr_u, va_u = split_units(raw.train["unit"].unique(), 0.25, seed=0)
    data = prepare(raw, tr_u, va_u, window=30, include_settings=False)

    def oom(*a, **k):
        raise RuntimeError("MPS backend out of memory (MPS allocated: 1 GiB)")

    monkeypatch.setattr(hpo, "fit", oom)
    st = hpo.make_study("gru", "FD001", tmp_path)
    obj = hpo.objective_factory("gru", data, 2, 2, torch.device("cpu"), log_mlflow=False)
    with pytest.raises(hpo.WorkerResourceError):
        st.optimize(obj, n_trials=1)
    assert hpo.finished_trials(st) == 0  # the failed trial does not use the budget
