"""Base class for PyTorch classifiers that use the timestamps, built on skorch.

Input: the array returned by ``to_dense(concatenate_time=True)``, shape
(n_series, n_signals + 1, n_steps), with the times as the last channel and NaN
for missing values and padding (the same input as NCDE and iBORF).

The base class turns it into the three tensors these models expect:

- ``x``: values and observation mask, shape (n_series, n_steps, 2 * n_signals).
  Values are min-max scaled per signal with the training data and set to 0 where
  not observed.
- ``t``: times, shape (n_series, n_steps). Each series starts at 0 (unless
  ``relative_time=False``) and times are divided by the longest training
  duration, so they are in [0, 1] on the training data whatever their unit.
- the labels, encoded as 0..k-1 (any labels are accepted and decoded back).

Training uses skorch: Adam, cross-entropy, a stratified validation split
(``val_size``) and early stopping on the validation loss that restores the best
epoch.

To train the torch module yourself, without skorch::

    clf = MTANDClassifier().fit_scaling(X_train)
    x, t = clf.to_tensors(X_train)
    module = clf.build_module(n_classes=3)
    logits = module(x, t)
"""

import warnings

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from skorch import NeuralNetClassifier
from skorch.callbacks import EarlyStopping
from skorch.dataset import ValidSplit


class _Net(NeuralNetClassifier):
    """A module may return (logits, aux_loss), with aux_loss of shape (batch,):
    the loss is then the cross-entropy plus the mean auxiliary loss."""

    def get_loss(self, y_pred, y_true, X=None, training=False):
        if isinstance(y_pred, tuple):
            logits, aux = y_pred
            return super().get_loss(logits, y_true, X, training) + aux.mean()
        return super().get_loss(y_pred, y_true, X, training)


class TimeAwareTorchClassifier(ClassifierMixin, BaseEstimator):
    """Subclasses define ``_module_class`` and ``_module_params()``."""

    _module_class = None

    def __init__(
        self,
        max_epochs=1000,
        lr=1e-3,
        batch_size=32,
        patience=50,
        val_size=0.25,
        relative_time=True,
        device="cpu",
        random_state=None,
        verbose=0,
    ):
        self.max_epochs = max_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.patience = patience
        self.val_size = val_size
        self.relative_time = relative_time
        self.device = device
        self.random_state = random_state
        self.verbose = verbose

    def _module_params(self):
        return {}

    # preprocessing ---------------------------------------------------------

    def _split_input(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 3 or X.shape[1] < 2:
            raise ValueError(
                "X must have shape (n_series, n_signals + 1, n_steps), with the "
                "times as the last channel: use to_dense(concatenate_time=True)"
            )
        values, times = X[:, :-1, :], X[:, -1, :]
        if self.relative_time:
            times = times - np.nanmin(times, axis=1, keepdims=True)
        return values, times

    def _fit_scaling(self, values, times):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN signals
            low = np.nanmin(values, axis=(0, 2))
            high = np.nanmax(values, axis=(0, 2))
            t_max = np.nanmax(times)
        self.value_min_ = np.nan_to_num(low, nan=0.0)
        span = np.nan_to_num(high - low, nan=1.0)
        self.value_span_ = np.where(span > 0, span, 1.0)
        self.time_scale_ = float(t_max) if np.isfinite(t_max) and t_max > 0 else 1.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(values, axis=(0, 2))
        # mean of each signal after scaling (0 for a signal never observed)
        self.value_mean_ = np.nan_to_num((mean - self.value_min_) / self.value_span_)

    def _tensors(self, X):
        values, times = self._split_input(X)
        mask = ~np.isnan(values)
        values = (values - self.value_min_[None, :, None]) / self.value_span_[
            None, :, None
        ]
        values = np.where(mask, values, 0.0)
        times = np.nan_to_num(times / self.time_scale_, nan=0.0)
        x = np.concatenate([values, mask], axis=1).transpose(0, 2, 1)
        return {
            "x": x.astype(np.float32),
            "t": times.astype(np.float32),
        }

    # direct use of the torch module -----------------------------------------

    def fit_scaling(self, X):
        """Learn the scaling of values and times from training data, without
        training a network. Use it with ``to_tensors`` and ``build_module`` to
        train the torch module with your own loop."""
        values, times = self._split_input(X)
        self._fit_scaling(values, times)
        self.n_features_ = values.shape[1]
        return self

    def to_tensors(self, X):
        """The inputs of the torch module for ``X`` (the array returned by
        ``to_dense(concatenate_time=True)``), as two tensors:

        - ``x``: (n_series, n_steps, 2 * n_signals), scaled values (0 where not
          observed) followed by the observation mask;
        - ``t``: (n_series, n_steps), scaled times (0 on padding).

        Needs ``fit`` or ``fit_scaling`` first.
        """
        if not hasattr(self, "time_scale_"):
            raise ValueError("Call fit or fit_scaling on the training data first.")
        arrays = self._tensors(X)
        return torch.from_numpy(arrays["x"]), torch.from_numpy(arrays["t"])

    def build_module(self, n_classes):
        """A new, untrained torch module with this classifier's hyperparameters,
        called as ``module(x, t)`` on the tensors of ``to_tensors``. Needs
        ``fit`` or ``fit_scaling`` first."""
        if not hasattr(self, "n_features_"):
            raise ValueError("Call fit or fit_scaling on the training data first.")
        return self._module_class(
            input_dim=self.n_features_, n_classes=n_classes, **self._module_params()
        )

    # sklearn API -----------------------------------------------------------

    def fit(self, X, y):
        self.label_encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.label_encoder_.classes_
        y_enc = self.label_encoder_.transform(y).astype(np.int64)
        values, times = self._split_input(X)
        self._fit_scaling(values, times)
        self.n_features_ = values.shape[1]

        # stratify when every class has at least two series, as PyPOTSWrapper does
        stratified = bool(self.val_size) and np.bincount(y_enc).min() >= 2

        if self.random_state is not None:
            torch.manual_seed(self.random_state)
        self.net_ = _Net(
            self._module_class,
            module__input_dim=self.n_features_,
            module__n_classes=len(self.classes_),
            **{f"module__{k}": v for k, v in self._module_params().items()},
            criterion=torch.nn.CrossEntropyLoss,
            optimizer=torch.optim.Adam,
            lr=self.lr,
            max_epochs=self.max_epochs,
            batch_size=self.batch_size,
            iterator_train__shuffle=True,
            train_split=(
                ValidSplit(
                    float(self.val_size),
                    stratified=stratified,
                    random_state=self.random_state,
                )
                if self.val_size
                else None
            ),
            callbacks=(
                [EarlyStopping(patience=self.patience, load_best=True)]
                if self.val_size
                else []
            ),
            device=self.device,
            verbose=self.verbose,
        )
        self.net_.fit(self._tensors(X), y_enc)
        return self

    def predict_proba(self, X):
        logits = self.net_.forward(self._tensors(X), training=False)
        if isinstance(logits, tuple):
            logits = logits[0]
        return torch.softmax(logits, dim=-1).cpu().numpy()

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
