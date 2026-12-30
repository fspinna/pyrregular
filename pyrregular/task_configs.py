"""Schema of the task configs of a dataset, and a validator for it.

A dataset stores its tasks in ``da.attrs["configs"]`` (written from
``metadata/<Dataset>.yml`` when the dataset is built), one entry per task::

    configs:
      default:                      # every dataset has a "default" config
        task: classification        # classification, regression, forecasting, other
        target: In-hospital_death   # per-series column to predict
        split: split_default        # per-series column with "train" / "test"
        exclude_from_features:      # per-series columns that give the target away
          - Survival
        level: series               # series (default) or observation

Fields:

- ``task``: required. ``other`` marks a dataset without a supervised task.
- ``target``, ``split``: required for classification and regression. Splits are
  per series and only ``train`` / ``test``; another protocol is another config.
- ``exclude_from_features``: per-series columns that must not be used as features
  for this task, because they are the target in another form (a label as text, a
  coarser or finer label) or reveal it (an outcome recorded after the fact). The
  target of another config is listed when it is defined from this target or
  defines it (a class defined by a number), not when it is independent of it. The
  target and split columns are always excluded and are not listed here.
  ``da.irr.get_static_features(task)`` returns the remaining columns.
- ``level``: ``series`` (default: one target per series) or ``observation`` (the
  target is a per-observation variable, e.g. anomaly labels).
- ``segment``: forecasting only, required there: the per-observation variable
  that marks history and future. ``split`` is then optional.
"""

import warnings

import numpy as np
import pandas as pd

TASKS = ("classification", "regression", "forecasting", "other")
LEVELS = ("series", "observation")
SPLIT_VALUES = ("train", "test")
_FIELDS = ("task", "target", "split", "exclude_from_features", "level", "segment")


def validate_configs(configs, da=None):
    """Raise ValueError listing every problem in a dataset's task configs.

    With ``da``, also check the configs against the data: target, split and
    excluded columns must be per-series coordinates, and split values must be
    ``train`` / ``test``. A target that is missing for some series is allowed,
    with a warning that says for how many.
    """
    problems = _problems(configs, da)
    if problems:
        raise ValueError("invalid task configs:\n- " + "\n- ".join(problems))
    if da is not None:
        for name, config in configs.items():
            target = config.get("target")
            if config.get("level", "series") != "series" or target not in da.coords:
                continue
            missing = int(pd.isna(da[target].values).sum())
            if missing:
                warnings.warn(
                    f"config {name!r}: the target {target!r} is missing for "
                    f"{missing} of {da.sizes['ts_id']} series; drop them before "
                    "training or evaluating on this task.",
                    stacklevel=2,
                )


def _problems(configs, da):
    if not isinstance(configs, dict) or not configs:
        return ["configs must be a non-empty mapping of config name -> config"]
    problems = []
    if "default" not in configs:
        problems.append('there is no "default" config')
    for name, config in configs.items():
        if not isinstance(config, dict):
            problems.append(f"{name}: must be a mapping, not {type(config).__name__}")
            continue
        problems += [f"{name}: {p}" for p in _config_problems(config, da)]
    return problems


def _config_problems(config, da):
    problems = []
    unknown = sorted(set(config) - set(_FIELDS))
    if unknown:
        problems.append(f"unknown field(s) {unknown}; fields are {list(_FIELDS)}")
    task = config.get("task")
    if task not in TASKS:
        problems.append(f"task must be one of {list(TASKS)}, not {task!r}")
    level = config.get("level", "series")
    if level not in LEVELS:
        problems.append(f"level must be one of {list(LEVELS)}, not {level!r}")

    required = {
        "classification": ("target", "split"),
        "regression": ("target", "split"),
        "forecasting": ("segment",),
    }.get(task, ())
    for field in required:
        if not isinstance(config.get(field), str):
            problems.append(f"{field} is required for a {task} task (a column name)")
    for field in ("target", "split", "segment"):
        value = config.get(field)
        if field not in required and value is not None and not isinstance(value, str):
            problems.append(f"{field} must be a column name or null, not {value!r}")
    if "segment" in config and task != "forecasting":
        problems.append("segment is only for forecasting tasks")

    excluded = config.get("exclude_from_features", [])
    if not isinstance(excluded, list) or not all(isinstance(c, str) for c in excluded):
        problems.append("exclude_from_features must be a list of column names")
        excluded = []
    if len(set(excluded)) != len(excluded):
        problems.append("exclude_from_features lists a column twice")
    for field in ("target", "split"):
        if config.get(field) in excluded:
            problems.append(
                f"exclude_from_features lists the {field} {config[field]!r}, "
                "which is always excluded"
            )

    if da is not None and not problems:
        problems += _data_problems(config, da, level, excluded)
    return problems


def _data_problems(config, da, level, excluded):
    problems = []
    series_columns = [
        ("split", config.get("split")),
        *[("exclude_from_features", c) for c in excluded],
    ]
    if level == "series":
        series_columns.insert(0, ("target", config.get("target")))
    for field, column in series_columns:
        if column is None:
            continue
        if column not in da.coords:
            problems.append(f"{field} {column!r} is not a coordinate of the dataset")
        elif da[column].dims != ("ts_id",):
            problems.append(
                f"{field} {column!r} must be a per-series coordinate (on ts_id), "
                f"not on {da[column].dims}"
            )
    split = config.get("split")
    if split in da.coords and da[split].dims == ("ts_id",):
        other = sorted(set(np.unique(da[split].values).tolist()) - set(SPLIT_VALUES))
        if other:
            problems.append(
                f"split {split!r} has values {other}; only {list(SPLIT_VALUES)} "
                "are allowed"
            )
    return problems
