"""GRU on values, observation mask and time since the last observation.

Che, Z., Purushotham, S., Cho, K., Sontag, D., & Liu, Y. (2018). Recurrent
Neural Networks for Multivariate Time Series with Missing Values. Scientific
Reports, 8, 6085.

The simple recurrent baseline of that paper (GRU-Simple): a standard GRU that
receives, at each step and for each signal, the value, whether it was observed,
and the time since its last observation. Unlike GRU-D, the model has no decay
mechanism: it has to learn what to do with the three inputs. Compared with
``grud_time`` it shows what the decay adds. Give it
``X, _ = da.irr.to_dense(concatenate_time=True)``.

A missing value is replaced by the last observed value of the signal (by the
training mean before its first observation). The time since the last
observation is measured on the real timestamps and divided by the mean gap
between consecutive timestamps of the training series, so that a typical gap is 1.
"""

import numpy as np
import torch
from torch import nn

from pyrregular.models._torch_base import TimeAwareTorchClassifier


class GRUSimple(nn.Module):
    """``x``: (batch, n_steps, 2 * input_dim), values then mask; ``t``: (batch, n_steps)."""

    def __init__(
        self,
        input_dim,
        n_classes=2,
        hidden_size=128,
        n_layers=1,
        dropout=0.0,
        x_mean=None,
        delta_scale=1.0,
    ):
        super().__init__()
        self.dim = input_dim
        self.delta_scale = float(delta_scale)
        mean = np.zeros(input_dim) if x_mean is None else np.asarray(x_mean)
        self.register_buffer("x_mean", torch.tensor(mean, dtype=torch.float32))
        self.gru = nn.GRU(3 * input_dim, hidden_size, n_layers, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_size, n_classes)

    def forward(self, x, t):
        values, mask = x[:, :, : self.dim], x[:, :, self.dim :]
        observed = mask > 0
        steps = torch.arange(x.shape[1], device=x.device)[None, :, None]
        # position of the last observation of each signal up to each step (-1: none)
        last = torch.where(observed, steps, -1).cummax(dim=1).values
        seen = last >= 0
        index = last.clamp(min=0)
        filled = torch.where(
            seen, values.gather(1, index), self.x_mean.expand_as(values)
        )
        # time since the previous observation of the signal (0 before the second one)
        previous = torch.cat([torch.full_like(last[:, :1], -1), last[:, :-1]], dim=1)
        times = t.unsqueeze(-1).expand_as(values)
        delta = torch.where(
            previous >= 0, times - times.gather(1, previous.clamp(min=0)), 0.0
        ).clamp(min=0)
        valid = observed.any(dim=-1)  # steps where the series has an observation
        delta = delta * valid.unsqueeze(-1) / self.delta_scale
        output, _ = self.gru(torch.cat([filled, mask, delta], dim=-1))
        # hidden state at the last step of each series (padding comes after it)
        length = valid.long().cumsum(dim=1).argmax(dim=1)
        final = output[torch.arange(x.shape[0], device=x.device), length]
        return self.out(self.dropout(final))


class GRUSimpleClassifier(TimeAwareTorchClassifier):
    """GRU on values, mask and time since the last observation (scikit-learn API).

    Training uses the same defaults as the other neural models (batch size 32, up
    to 1000 epochs, early stopping with patience 50, best epoch restored, Adam lr
    1e-3). Not tuned.
    """

    _module_class = GRUSimple

    def __init__(
        self,
        hidden_size=128,
        n_layers=1,
        dropout=0.0,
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
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.dropout = dropout

    def _fit_scaling(self, values, times):
        super()._fit_scaling(values, times)
        # mean gap between consecutive timestamps, in the scaled time of the model
        gaps = np.diff(times / self.time_scale_, axis=1)
        gaps = gaps[np.isfinite(gaps) & (gaps > 0)]
        self.delta_scale_ = float(gaps.mean()) if len(gaps) else 1.0

    def _module_params(self):
        return dict(
            hidden_size=self.hidden_size,
            n_layers=self.n_layers,
            dropout=self.dropout,
            x_mean=self.value_mean_.tolist(),
            delta_scale=self.delta_scale_,
        )


gru_simple_pipeline = GRUSimpleClassifier()
"""This pipeline applies a GRU on values, mask and time since the last
observation. It needs the times: give it ``to_dense(concatenate_time=True)``."""
