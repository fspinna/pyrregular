"""Summary-statistics baseline.
Per-channel mean, standard deviation, minimum and maximum over the whole series,
computed on observed values only, fed to a random forest. It ignores the shape of
the series and when it was sampled: a method that does not beat it on a dataset is
not using the series' shape there. Not one of the paper's models.
"""

import warnings

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline


class SummaryStatistics(TransformerMixin, BaseEstimator):
    """Mean, std, min and max of each channel, ignoring NaN (missing or padding).

    Input: X of shape (n_series, n_channels, n_timestamps), as returned by
    `da.irr.to_dense()`. Output: (n_series, 4 * n_channels), grouped by statistic
    (all means, then all stds, mins, maxs). A channel with no observed value in a
    series gets 0 for its four features.
    """

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        with warnings.catch_warnings():
            # all-NaN channel: "Mean of empty slice" etc.; filled with 0 below
            warnings.simplefilter("ignore", RuntimeWarning)
            features = np.concatenate(
                [f(X, axis=2) for f in (np.nanmean, np.nanstd, np.nanmin, np.nanmax)],
                axis=1,
            )
        return np.nan_to_num(features, nan=0.0)


summary_stats_rf_pipeline = make_pipeline(
    SummaryStatistics(),
    RandomForestClassifier(n_estimators=500),
)
"""This pipeline applies SummaryStatistics → RandomForestClassifier (500 trees)."""
