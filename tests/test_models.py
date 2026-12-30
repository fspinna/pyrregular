"""Smoke tests for the model pipelines in pyrregular.models.

Each pipeline is cloned (the module-level objects are shared), fitted briefly on
a small synthetic irregular dataset, and must predict valid labels. A test is
skipped when the libraries its pipeline needs are not installed, so this file
also runs (all skipped) in an environment without the models extra.
"""

import importlib

import numpy as np
import pytest
from sklearn.base import clone

pytestmark = pytest.mark.models

N_SERIES, N_SIGNALS, MAX_LEN = 40, 3, 30


@pytest.fixture(scope="module")
def data():
    """Padded irregular series as to_dense returns them, two classes."""
    rng = np.random.default_rng(0)
    X = np.full((N_SERIES, N_SIGNALS, MAX_LEN), np.nan)
    T = np.full((N_SERIES, 1, MAX_LEN), np.nan)
    y = np.arange(N_SERIES) % 2
    for i in range(N_SERIES):
        n = rng.integers(15, MAX_LEN + 1)
        times = np.sort(rng.choice(200, size=n, replace=False)).astype(float)
        T[i, 0, :n] = times
        X[i, :, :n] = np.sin(times / 10 + 2 * y[i]) + 0.1 * rng.normal(
            size=(N_SIGNALS, n)
        )
        X[i, :, :n][rng.random((N_SIGNALS, n)) < 0.2] = np.nan  # missing values
    train = np.arange(N_SERIES) % 4 != 0
    return X, np.concatenate([X, T], axis=1), y, train


# module, pipeline name, libraries it needs, whether it needs the time channel
PIPELINES = [
    ("aeon_borf", "aeon_borf_pipeline", ["aeon", "lightgbm"], False),
    ("borf", "borf_pipeline", ["fast_borf", "lightgbm"], False),
    ("borf", "iborf_pipeline", ["fast_borf", "lightgbm"], True),
    ("brits", "brits_pipeline", ["pypots"], False),
    ("grud", "grud_pipeline", ["pypots"], False),
    ("gru_simple", "gru_simple_pipeline", ["torch", "skorch"], True),
    ("grud_time", "grud_time_pipeline", ["torch", "skorch"], True),
    ("ipnet", "ipnet_pipeline", ["torch", "skorch"], True),
    ("knn", "knn_dtw", ["tslearn"], False),
    ("lgbm", "lgbm_pipeline", ["sktime", "lightgbm"], False),
    ("mtand", "mtand_pipeline", ["torch", "skorch"], True),
    ("ncde", "ncde_pipeline", ["jax", "equinox", "optax", "diffrax"], True),
    ("raindrop", "raindrop_pipeline", ["pypots", "torch_scatter"], False),
    ("rifc", "rifc_pipeline", ["sktime", "lightgbm"], False),
    ("rocket", "rocket_pipeline", ["sktime", "lightgbm"], False),
    ("saits", "saits_pipeline", ["pypots"], False),
    ("seft", "seft_pipeline", ["torch", "skorch"], True),
    ("svm", "svm_pipeline", ["sktime", "tslearn"], False),
    ("sampling_stats", "sampling_stats_rf_pipeline", [], True),
    ("summary_stats", "summary_stats_rf_pipeline", [], False),
    ("timesnet", "timesnet_pipeline", ["pypots"], False),
    ("transformer_time", "transformer_time_pipeline", ["torch", "skorch"], True),
]


def _short(model):
    """Train deep models for as little as possible."""
    if hasattr(model, "model_params"):  # pypots wrappers
        model.model_params = {**model.model_params, "epochs": 1, "patience": 1}
    if hasattr(model, "max_iter") and hasattr(model, "print_step"):  # NCDE
        model.set_params(max_iter=2, print_step=1000)
    if hasattr(model, "max_epochs"):  # skorch-based models
        model.set_params(max_epochs=2)
    return model


def _pipeline(module, name, libs):
    for lib in libs:
        pytest.importorskip(lib)
    return getattr(importlib.import_module(f"pyrregular.models.{module}"), name)


@pytest.mark.parametrize(
    "module, name, libs, needs_time", PIPELINES, ids=[p[1] for p in PIPELINES]
)
def test_pipeline_fit_predict(data, module, name, libs, needs_time):
    X, X_time, y, train = data
    X = X_time if needs_time else X
    model = _short(clone(_pipeline(module, name, libs)))
    model.fit(X[train], y[train])
    pred = np.asarray(model.predict(X[~train]))
    assert pred.shape == ((~train).sum(),)
    assert set(np.unique(pred)) <= set(np.unique(y))
    proba = np.asarray(model.predict_proba(X[~train]))
    assert proba.shape == ((~train).sum(), 2)


def test_pypots_any_labels_and_refit(data):
    X, _, y, train = data
    model = _short(clone(_pipeline("grud", "grud_pipeline", ["pypots"])))
    labels = np.array(["run", "walk"])[y]
    model.fit(X[train], labels[train])
    model.fit(X[train], labels[train])  # a second fit used to fail
    assert set(model.predict(X[~train])) <= {"run", "walk"}
    assert list(model.classes_) == ["run", "walk"]


def test_rifc_supports_sklearn_tools(data):
    from sklearn.model_selection import cross_val_score

    X, _, y, _ = data
    rifc = _pipeline("rifc", "rifc_pipeline", ["sktime", "lightgbm"])
    assert "randomintervalfeatureclassifier__n_intervals" in rifc.get_params()
    scores = cross_val_score(clone(rifc), X, y, cv=2)
    assert scores.shape == (2,)


def test_ncde_writes_no_files(data, tmp_path, monkeypatch):
    # NCDE used to save best_model.eqx in the current directory during fit
    X, X_time, y, train = data
    ncde = _pipeline("ncde", "ncde_pipeline", ["jax", "equinox", "optax", "diffrax"])
    monkeypatch.chdir(tmp_path)
    _short(clone(ncde)).fit(X_time[train], y[train])
    assert list(tmp_path.iterdir()) == []


def test_get_paper_model():
    pytest.importorskip("sktime")
    pytest.importorskip("lightgbm")
    from pyrregular.models import get_paper_model
    from pyrregular.models.lgbm import lgbm_pipeline

    model = get_paper_model("LGBM")
    assert model is not lgbm_pipeline  # a copy, not the shared module object
    assert type(model) is type(lgbm_pipeline)


def test_svm_predict_proba_any_labels(data):
    # the one-hot used to index with the labels themselves (only 0..k-1 worked)
    X, _, y, train = data
    svm = _pipeline("svm", "svm_pipeline", ["sktime", "tslearn"])
    labels = np.array(["run", "walk"])[y]
    model = clone(svm).fit(X[train], labels[train])
    proba = model.predict_proba(X[~train])
    assert np.array_equal(
        model.classes_[proba.argmax(axis=1)], model.predict(X[~train])
    )


TIME_AWARE_TORCH = [
    "mtand",
    "seft",
    "grud_time",
    "ipnet",
    "gru_simple",
    "transformer_time",
]


@pytest.mark.parametrize("module", TIME_AWARE_TORCH)
def test_time_aware_torch_any_labels_and_seed(data, module):
    _, X_time, y, train = data
    pipeline = _pipeline(module, f"{module}_pipeline", ["torch", "skorch"])
    labels = np.array(["run", "walk"])[y]
    probas = []
    for _ in range(2):
        model = _short(clone(pipeline)).set_params(random_state=0)
        model.fit(X_time[train], labels[train])
        assert set(model.predict(X_time[~train])) <= {"run", "walk"}
        probas.append(model.predict_proba(X_time[~train]))
    np.testing.assert_allclose(probas[0], probas[1], rtol=1e-5)  # same seed


@pytest.mark.parametrize("module", TIME_AWARE_TORCH)
def test_time_aware_torch_needs_the_time_channel(data, module):
    X, _, y, train = data
    pipeline = _pipeline(module, f"{module}_pipeline", ["torch", "skorch"])
    with pytest.raises(ValueError, match="concatenate_time"):
        _short(clone(pipeline)).fit(X[train][:, :1], y[train])


@pytest.mark.parametrize("module", TIME_AWARE_TORCH)
def test_time_aware_torch_module_can_be_used_directly(data, module):
    torch = pytest.importorskip("torch")

    _, X_time, y, train = data
    pipeline = clone(_pipeline(module, f"{module}_pipeline", ["torch", "skorch"]))
    with pytest.raises(ValueError, match="fit_scaling"):
        pipeline.to_tensors(X_time[train])
    pipeline.fit_scaling(X_time[train])
    x, t = pipeline.to_tensors(X_time[train])
    n_series, n_channels, n_steps = X_time[train].shape
    assert x.shape == (n_series, n_steps, 2 * (n_channels - 1))
    assert t.shape == (n_series, n_steps)
    assert x.dtype == t.dtype == torch.float32
    assert not torch.isnan(x).any() and not torch.isnan(t).any()
    net = pipeline.build_module(n_classes=2)
    assert isinstance(net, torch.nn.Module)
    out = net(x, t)
    logits = out[0] if isinstance(out, tuple) else out
    assert logits.shape == (n_series, 2)
    logits.sum().backward()  # trainable with a plain torch loop
