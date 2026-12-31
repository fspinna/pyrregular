"""The benchmark of the pyrregular paper, as it was run.

The paper (ICLR 2026) evaluates 12 classifiers on 34 datasets. Everything here
is pinned to that setting, whatever the defaults of the installed release:

- the data are those of ``data-v1`` (later data versions fix and change some
  datasets, their names and their splits);
- the names are those of the paper's tables (``Mimic3``, ``Taxi``);
- each model gets the input it got in the paper: the values only, or, for
  NCDE, the values plus the normalised time as the last channel;
- the train/test split is the one stored in the dataset.

    from pyrregular import paper

    X_train, y_train, X_test, y_test = paper.load("Garment", model="ROCKET")
    model = paper.get_model("ROCKET").fit(X_train, y_train)
    model.score(X_test, y_test)
    paper.results("accuracy").loc["Garment", "ROCKET"]

The numbers of the paper also depend on the versions of the model libraries,
which changed during the experiments: expect small differences.
"""

import pathlib

import pandas as pd

from pyrregular.data_utils import list_paper_datasets
from pyrregular.models import PAPER_MODELS, get_paper_model
from pyrregular.repository import load_dataset_from_huggingface_via_xarray

DATA_VERSION = "data-v1"

# keyword arguments of `da.irr.to_dense` used in the paper
VALUES_ONLY = dict(ts_level=True, index_scale=1e-9, absolute_time=True)
VALUES_AND_TIME = dict(
    ts_level=True, index_scale=1e-9, concatenate_time=True, normalize_time=True
)
# the models that were given the time; the others got the values only
TIME_AS_CHANNEL = ("NCDE",)

METRICS = (
    "accuracy",
    "balanced_accuracy",
    "f1",
    "precision",
    "recall",
    "jaccard",
    "roc_auc",
    "fit_time",
    "predict_time",
    "total_time",
)

_RESULTS_DIR = pathlib.Path(__file__).parent / "paper_results"


def list_datasets():
    """The 34 datasets of the paper, with the names of its tables."""
    return list_paper_datasets(DATA_VERSION)


def list_models():
    """The 12 models of the paper, with the names of its tables."""
    return list(PAPER_MODELS)


def get_model(name):
    """An unfitted copy of a paper model's pipeline (imports its library)."""
    _check_model(name)
    return get_paper_model(name)


def conversion(model=None):
    """The ``to_dense`` keyword arguments a model was given in the paper."""
    if model is not None:
        _check_model(model)
    return dict(VALUES_AND_TIME if model in TIME_AS_CHANNEL else VALUES_ONLY)


def load_dataset(name, api_token=None):
    """A paper dataset, from ``data-v1``. Today's name of a renamed dataset is
    accepted too (``Mimic3Demo`` loads ``Mimic3``)."""
    return load_dataset_from_huggingface_via_xarray(
        name, api_token=api_token, data_version=DATA_VERSION
    )


def load(name, model=None, api_token=None):
    """``X_train, y_train, X_test, y_test`` of a paper dataset, as in the paper.

    model: the paper model the arrays are for (see ``list_models``); it decides
    whether the time is added as the last channel. ``None``: the values only,
    which is what every model but NCDE was given.
    """
    import pyrregular.accessor  # noqa: F401  (registers the .irr accessor)

    da = load_dataset(name, api_token=api_token).data
    y, split = da.irr.get_task_target_and_split()
    X, _ = da.irr.to_dense(**conversion(model))
    train, test = split == "train", split == "test"
    return X[train], y[train], X[test], y[test]


def results(metric="accuracy", statistic="mean"):
    """A result table of the paper: one row per dataset, one column per model.

    metric: one of ``METRICS``. statistic: "mean" or "std" over the runs.
    """
    if metric not in METRICS:
        raise ValueError(f"Unknown metric {metric!r}; choose among {METRICS}.")
    if statistic not in ("mean", "std"):
        raise ValueError(f'statistic is "mean" or "std", not {statistic!r}.')
    table = pd.read_csv(_RESULTS_DIR / f"{metric}_{statistic}.csv", index_col="dataset")
    return table.drop(columns="abbreviation")


def _check_model(name):
    if name not in PAPER_MODELS:
        raise ValueError(
            f"{name!r} is not a model of the paper; choose among {list(PAPER_MODELS)}."
        )
