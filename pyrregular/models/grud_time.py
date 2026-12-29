"""GRU-D with the real timestamps.

Che, Z., Purushotham, S., Cho, K., Sontag, D., & Liu, Y. (2018). Recurrent
Neural Networks for Multivariate Time Series with Missing Values. Scientific
Reports, 8, 6085.

GRU-D decays the last observed value of each signal towards its mean, and the
hidden state towards zero, as the time since the last observation grows. The
paper's GRU-D in pyrregular (``grud_pipeline``, through PyPOTS) measures that
time in steps of the dense array; this version measures it with the real
timestamps, so the two together show what the timing adds to the same model.
Give it ``X, _ = da.irr.to_dense(concatenate_time=True)``.

Written from the equations of the paper:

- delta (time since the last observation of each signal):
  delta_t = s_t - s_{t-1} + (1 - m_{t-1}) * delta_{t-1}, delta_1 = 0
- input decay: gamma_x = exp(-relu(w_x * delta + b_x)), one weight per signal
- hidden decay: gamma_h = exp(-relu(W_h delta + b_h))
- x_hat = m * x + (1 - m) * (gamma_x * x_last + (1 - gamma_x) * x_mean)
- h = GRU([x_hat, m], gamma_h * h); the class comes from the last hidden state.

Padding steps (no observation in the series) leave the state unchanged.
"""

import numpy as np
import torch
from torch import nn

from pyrregular.models._torch_base import TimeAwareTorchClassifier


class GRUD(nn.Module):
    """``x``: (batch, n_steps, 2 * input_dim), values then mask; ``t``: (batch, n_steps)."""

    def __init__(
        self, input_dim, n_classes=2, hidden_size=256, dropout=0.0, x_mean=None
    ):
        super().__init__()
        self.dim = input_dim
        self.hidden_size = hidden_size
        mean = np.zeros(input_dim) if x_mean is None else np.asarray(x_mean)
        self.register_buffer("x_mean", torch.tensor(mean, dtype=torch.float32))
        self.w_x = nn.Parameter(torch.zeros(input_dim))  # diagonal input decay
        self.b_x = nn.Parameter(torch.zeros(input_dim))
        self.decay_h = nn.Linear(input_dim, hidden_size)
        self.cell = nn.GRUCell(2 * input_dim, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_size, n_classes)

    def forward(self, x, t):
        b, n_steps, _ = x.shape
        values, mask = x[:, :, : self.dim], x[:, :, self.dim :]
        valid = (mask.sum(-1) > 0).float().unsqueeze(-1)  # (b, T, 1)
        h = x.new_zeros(b, self.hidden_size)
        x_last = self.x_mean.expand(b, -1)
        delta = x.new_zeros(b, self.dim)
        m_prev = x.new_zeros(b, self.dim)
        t_prev = t[:, 0]
        for step in range(n_steps):
            m, v, ok = mask[:, step], values[:, step], valid[:, step]
            if step > 0:
                gap = (t[:, step] - t_prev).clamp(min=0).unsqueeze(-1)
                new_delta = gap + (1 - m_prev) * delta
                delta = ok * new_delta + (1 - ok) * delta
            gamma_x = torch.exp(-torch.relu(self.w_x * delta + self.b_x))
            gamma_h = torch.exp(-torch.relu(self.decay_h(delta)))
            x_hat = m * v + (1 - m) * (gamma_x * x_last + (1 - gamma_x) * self.x_mean)
            h_new = self.cell(torch.cat([x_hat, m], -1), gamma_h * h)
            h = ok * h_new + (1 - ok) * h
            x_last = m * v + (1 - m) * x_last
            m_prev = ok * m + (1 - ok) * m_prev
            t_prev = torch.where(ok.squeeze(-1) > 0, t[:, step], t_prev)
        return self.out(self.dropout(h))


class GRUDTimeClassifier(TimeAwareTorchClassifier):
    """GRU-D on the real timestamps, with the scikit-learn API.

    hidden_size 256 as the paper's GRU-D in pyrregular; training uses the same
    defaults as the other neural models (batch size 32, up to 1000 epochs, early
    stopping with patience 50, best epoch restored, Adam lr 1e-3). Not tuned.
    """

    _module_class = GRUD

    def __init__(
        self,
        hidden_size=256,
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
        self.dropout = dropout

    def _module_params(self):
        return dict(
            hidden_size=self.hidden_size,
            dropout=self.dropout,
            x_mean=self.value_mean_.tolist(),
        )


grud_time_pipeline = GRUDTimeClassifier()
"""This pipeline applies GRU-D with the real timestamps. It needs the times: give
it ``to_dense(concatenate_time=True)``."""
