"""IP-Net: Interpolation-Prediction Networks.

Shukla, S. N., & Marlin, B. M. (2019). Interpolation-Prediction Networks for
Irregularly Sampled Time Series. ICLR 2019.

A semi-parametric interpolation network turns each irregular series into values
on a regular grid of reference points, and a GRU classifies the grid. For every
signal and reference point it gives three channels: a smooth interpolant mixed
across signals, the intensity (how much data is near that point) and a
transient component (a sharper interpolant minus the smooth one). During
training, part of the observations is held out and reconstructed from the rest,
as an auxiliary loss. It uses the real timestamps: give it
``X, _ = da.irr.to_dense(concatenate_time=True)``.

This is a PyTorch reimplementation following the authors' Keras code,
https://github.com/mlds-lab/interp-net (src/interpolation_layer.py and
src/multivariate_example.py; MIT License, copyright (c) 2019 Machine Learning
for Data Science), with its defaults: 192 reference points, kappa 10, GRU with
100 units and dropout 0.2, reconstruction of 20% of the observations of every
signal with at least 10 of them, reconstruction loss weight 1. Differences: the
held-out observations are drawn again at every batch (the original draws them
once); the reconstruction error is not divided by per-signal standard deviations
(the original hard-codes those of its 12 MIMIC-III variables; here values are
already scaled); the GRU has input dropout but no recurrent dropout (not in
torch's GRU); times, scaled to [0, 1] on the training data by
TimeAwareTorchClassifier, are mapped to [0, 48], the range of the original
experiments (48 hours), so that the initial kernel width is the same.
"""

import torch
import torch.nn.functional as F
from torch import nn

from pyrregular.models._torch_base import TimeAwareTorchClassifier


class IPNet(nn.Module):
    """``x``: (batch, n_steps, 2 * input_dim), values then mask; ``t``: (batch, n_steps)."""

    def __init__(
        self,
        input_dim,
        n_classes=2,
        ref_points=192,
        hidden_units=100,
        dropout=0.2,
        kappa=10.0,
        time_range=48.0,
        hold_out=0.2,
        min_hold_out_count=10,
        x_mean=None,
    ):
        super().__init__()
        self.dim = input_dim
        self.kappa = kappa
        self.time_range = time_range
        self.hold_out = hold_out
        self.min_hold_out_count = min_hold_out_count
        mean = torch.zeros(input_dim) if x_mean is None else torch.tensor(x_mean)
        self.register_buffer("x_mean", mean.float())
        self.register_buffer("ref", torch.linspace(0, time_range, ref_points))
        self.kernel = nn.Parameter(torch.zeros(input_dim))  # alpha = softplus
        self.rho = nn.Parameter(torch.eye(input_dim))  # cross-channel mixing
        self.gru = nn.GRU(3 * input_dim, hidden_units, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_units, n_classes)

    def _interpolate(self, t, values, mask, queries, kappa=1.0):
        """Kernel interpolation of every signal at the query times.

        t: (b, T), values and mask: (b, d, T), queries: (b or 1, Q).
        Returns the interpolant y and the log kernel mass w, both (b, d, Q).
        """
        alpha = F.softplus(self.kernel).view(1, -1, 1, 1)
        dist2 = (t.unsqueeze(-1) - queries.unsqueeze(1)) ** 2  # (b, T, Q)
        logits = -kappa * alpha * dist2.unsqueeze(1)  # (b, d, T, Q)
        logits = logits.masked_fill(mask.unsqueeze(-1) == 0, float("-inf"))
        w = torch.logsumexp(logits, dim=2)
        y = (torch.softmax(logits, dim=2) * values.unsqueeze(-1)).sum(2)
        return y, w

    def _cross_channel(self, y, w, valid=None):
        """Smooth interpolant mixed across signals, weighted by their intensity."""
        pi = torch.softmax(w, dim=1)  # over signals, per query point
        if valid is None:
            mu = y.mean(-1, keepdim=True)
        else:
            mu = (y * valid).sum(-1, keepdim=True) / valid.sum(-1, keepdim=True).clamp(
                min=1
            )
        return torch.einsum("bkq,kj->bjq", pi * (y - mu), self.rho) + mu

    def forward(self, x, t):
        values = x[:, :, : self.dim].transpose(1, 2)  # (b, d, T)
        mask = x[:, :, self.dim :].transpose(1, 2)
        t = t * self.time_range
        # a signal never observed in a series gets one observation at its mean
        # (first step), so that every kernel sum has a term, as the original does
        empty = mask.sum(-1) == 0  # (b, d)
        first = torch.zeros_like(mask)
        first[:, :, 0] = 1.0
        fill = empty.unsqueeze(-1) * first
        mask = mask + fill
        values = values + fill * self.x_mean.view(1, -1, 1)

        # prediction branch: all observations, at the reference points
        ref = self.ref.unsqueeze(0)
        y, w = self._interpolate(t, values, mask, ref)
        y_tr, _ = self._interpolate(t, values, mask, ref, kappa=self.kappa)
        smooth = self._cross_channel(y, w)
        grid = torch.cat([smooth, torch.exp(w), y_tr - smooth], 1)  # (b, 3d, R)
        _, h = self.gru(self.dropout(grid.transpose(1, 2)))
        logits = self.out(h[-1])

        # reconstruction branch: hold out part of the observations and
        # interpolate them back from the others, at the observed times
        count = mask.sum(-1, keepdim=True)
        can_drop = (count >= self.min_hold_out_count).float()
        held = (torch.rand_like(mask) < self.hold_out).float() * mask * can_drop
        # never hold out every observation of a signal
        held = held * ((mask - held).sum(-1, keepdim=True) > 0).float()
        kept = mask - held
        y_rec, w_rec = self._interpolate(t, values, kept, t)
        valid = (mask.sum(1, keepdim=True) > 0).float()  # steps of the series
        rec = self._cross_channel(y_rec, w_rec, valid)
        err = ((values - rec) ** 2 * held).sum(-1) / held.sum(-1).clamp(min=1)
        return logits, err.mean(1)  # aux loss per series


class IPNetClassifier(TimeAwareTorchClassifier):
    """IP-Net with the scikit-learn API (see TimeAwareTorchClassifier).

    The network uses the defaults of the authors' code; training uses the same
    defaults as pyrregular's other neural models (batch size 32, up to 1000
    epochs, early stopping with patience 50 on the validation loss, best epoch
    restored, Adam lr 1e-3). Not tuned per dataset.
    """

    _module_class = IPNet

    def __init__(
        self,
        ref_points=192,
        hidden_units=100,
        dropout=0.2,
        kappa=10.0,
        hold_out=0.2,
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
        super().__init__(
            max_epochs=max_epochs,
            lr=lr,
            batch_size=batch_size,
            patience=patience,
            val_size=val_size,
            relative_time=relative_time,
            device=device,
            random_state=random_state,
            verbose=verbose,
        )
        self.ref_points = ref_points
        self.hidden_units = hidden_units
        self.dropout = dropout
        self.kappa = kappa
        self.hold_out = hold_out

    def _module_params(self):
        return dict(
            ref_points=self.ref_points,
            hidden_units=self.hidden_units,
            dropout=self.dropout,
            kappa=self.kappa,
            hold_out=self.hold_out,
            x_mean=self.value_mean_.tolist(),
        )


ipnet_pipeline = IPNetClassifier()
"""This pipeline applies IP-Net. It needs the times: give it
``to_dense(concatenate_time=True)``."""
