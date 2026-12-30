"""Sampling-pattern baseline.
Statistics of when each signal was observed (how many observations, how far
apart), fed to a random forest. It never looks at the values: together with the
summary-statistics baseline it shows whether a dataset can be solved from the
values, from the sampling pattern, or from neither. Not one of the paper's models.
"""

import warnings

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline


class SamplingStatistics(TransformerMixin, BaseEstimator):
    """Features of the sampling pattern of each series; the values are not used.

    Input: X of shape (n_series, n_signals + 1, n_timestamps) with the times as
    the last channel, as returned by `da.irr.to_dense(concatenate_time=True)`.

    Output: (n_series, 11 * n_signals + 4). For each signal:

    - number of observations, and fraction of the series' timestamps where it is
      observed;
    - mean, std, min, max of the gaps between its consecutive observations;
    - where its observations fall inside the series: mean, std and the three
      quartiles of their times, rescaled so that the series goes from 0 to 1.

    For the series: number of timestamps, duration, and mean and std of the gaps
    between consecutive timestamps. A statistic that cannot be computed (for
    example the gaps of a signal observed once) is 0.
    """

    def fit(self, X, y=None):
        X = np.asarray(X)
        if X.ndim != 3 or X.shape[1] < 2:
            raise ValueError(
                "X must have shape (n_series, n_signals + 1, n_steps), with the "
                "times as the last channel: use to_dense(concatenate_time=True)"
            )
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        times = X[:, -1:, :]  # (n, 1, T)
        observed = ~np.isnan(X[:, :-1, :])  # (n, signals, T)
        step = ~np.isnan(times)  # (n, 1, T): the series has this timestamp

        def gap_statistics(mask):
            # time since the previous position where mask is true, at each such position
            seen = np.where(mask, times, -np.inf)
            previous = np.maximum.accumulate(seen, axis=2)
            previous = np.concatenate(
                [np.full_like(previous[:, :, :1], -np.inf), previous[:, :, :-1]], axis=2
            )
            gaps = np.where(mask & np.isfinite(previous), times - previous, np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # no gap at all
                return [
                    f(gaps, axis=2)
                    for f in (np.nanmean, np.nanstd, np.nanmin, np.nanmax)
                ]

        n_steps = step.sum(axis=2)  # (n, 1)
        count = observed.sum(axis=2)  # (n, signals)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # series with no timestamp
            fraction = count / n_steps
            duration = np.nanmax(times, axis=2) - np.nanmin(times, axis=2)
            # observation times on the series' own span: 0 = first, 1 = last timestamp
            start = np.nanmin(times, axis=2, keepdims=True)
            span = np.nanmax(times, axis=2, keepdims=True) - start
            position = np.where(observed, (times - start) / span, np.nan)
            where = [np.nanmean(position, axis=2), np.nanstd(position, axis=2)] + list(
                np.nanquantile(position, [0.25, 0.5, 0.75], axis=2)
            )
        features = np.concatenate(
            [count, fraction, *gap_statistics(observed), *where]
            + [n_steps, duration, *gap_statistics(step)[:2]],
            axis=1,
        )
        return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


sampling_stats_rf_pipeline = make_pipeline(
    SamplingStatistics(),
    RandomForestClassifier(n_estimators=500),
)
"""This pipeline applies SamplingStatistics → RandomForestClassifier (500 trees).
It needs the times: give it ``to_dense(concatenate_time=True)``."""
