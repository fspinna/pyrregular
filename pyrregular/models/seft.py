"""SeFT: Set Functions for Time Series (SeFT-Attn).

Horn, M., Moor, M., Bock, C., Rieck, B., & Borgwardt, K. (2020). Set Functions
for Time Series. ICML 2020.

Each observed value is one element of a set: (time encoding, value, one-hot of
its signal). Missing values are not elements, so nothing is imputed or aligned.
A network phi encodes every element; attention with a learned query per head,
whose keys see the element and a summary of the whole set, weighs the elements;
the weighted sums of the heads go through a network rho to the classes. It uses
the real timestamps: give it ``X, _ = da.irr.to_dense(concatenate_time=True)``.

This is a PyTorch reimplementation following the authors' TensorFlow code,
https://github.com/BorgwardtLab/Set_Functions_for_Time_Series
(seft/models/deep_set_attention.py, BSD-3-Clause, copyright 2020 Max Horn), with
its default hyperparameters. Differences: there is no demographics element
(to_dense gives no static features); the set is kept padded with a mask instead
of being flattened into segments; times, scaled to [0, 1] on the training data
by TimeAwareTorchClassifier, are multiplied by ``max_timescale`` before the
positional encoding, so that the slowest timescale spans the training duration.
"""

import math

import numpy as np
import torch
from torch import nn

from pyrregular.models._torch_base import TimeAwareTorchClassifier


def _mlp(d_in, width, n_layers, d_out, dropout=0.0):
    """n_layers x (Linear(width), ReLU, Dropout) then Linear(d_out), ReLU."""
    layers, d = [], d_in
    for _ in range(n_layers):
        layers += [nn.Linear(d, width), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        d = width
    layers += [nn.Linear(d, d_out), nn.ReLU()]
    return nn.Sequential(*layers)


class SeFTAttention(nn.Module):
    """SeFT-Attn on a padded set of observations.

    ``x``: (batch, n_steps, 2 * input_dim), values then observation mask.
    ``t``: (batch, n_steps), times scaled to about [0, 1].
    """

    def __init__(
        self,
        input_dim,
        n_classes=2,
        n_phi_layers=3,
        phi_width=32,
        phi_dropout=0.0,
        n_psi_layers=2,
        psi_width=64,
        psi_latent_width=128,
        dot_prod_dim=128,
        n_heads=4,
        attn_dropout=0.1,
        latent_width=128,
        n_rho_layers=3,
        rho_width=32,
        rho_dropout=0.0,
        max_timescale=100.0,
        n_positional_dims=4,
    ):
        super().__init__()
        self.dim = input_dim
        self.n_heads = n_heads
        self.dot_prod_dim = dot_prod_dim
        self.attn_dropout = attn_dropout
        self.max_timescale = max_timescale
        n_timescales = n_positional_dims // 2
        self.register_buffer(
            "timescales",
            torch.tensor(
                max_timescale ** np.linspace(0, 1, n_timescales), dtype=torch.float32
            ),
        )
        self.register_buffer("onehot", torch.eye(input_dim))
        d_in = 2 * n_timescales + 1 + input_dim

        self.phi = _mlp(d_in, phi_width, n_phi_layers, latent_width, phi_dropout)
        self.psi = _mlp(d_in, psi_width, n_psi_layers, psi_latent_width)
        self.rho_attn = nn.Sequential(
            nn.Linear(psi_latent_width, psi_latent_width), nn.ReLU()
        )
        self.W_k = nn.Linear(
            d_in + psi_latent_width, n_heads * dot_prod_dim, bias=False
        )
        self.W_q = nn.Parameter(torch.zeros(n_heads, dot_prod_dim))
        rho = []
        d = n_heads * latent_width
        for _ in range(n_rho_layers):
            rho += [nn.Linear(d, rho_width), nn.ReLU()]
            if rho_dropout > 0:
                rho.append(nn.Dropout(rho_dropout))
            d = rho_width
        rho.append(nn.Linear(d, n_classes))
        self.rho = nn.Sequential(*rho)

        for module in self.modules():  # he_uniform, zero bias, as the original
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _elements(self, x, t):
        """Every (time step, signal) cell as a set element, and the mask."""
        b, n_steps, _ = x.shape
        values, mask = x[:, :, : self.dim], x[:, :, self.dim :] > 0
        scaled = (t * self.max_timescale).unsqueeze(-1) / self.timescales
        pe = torch.cat([torch.sin(scaled), torch.cos(scaled)], -1)  # (b, T, P)
        pe = pe.unsqueeze(2).expand(-1, -1, self.dim, -1)
        onehot = self.onehot.expand(b, n_steps, -1, -1)
        elements = torch.cat([pe, values.unsqueeze(-1), onehot], -1)
        return elements.reshape(b, n_steps * self.dim, -1), mask.reshape(b, -1)

    def forward(self, x, t):
        elements, mask = self._elements(x, t)  # (b, N, d_in), (b, N)
        weight = mask.unsqueeze(-1).float()
        count = weight.sum(1).clamp(min=1.0)

        enc = self.phi(elements)  # (b, N, latent)
        summary = (self.psi(elements) * weight).sum(1) / count  # set mean
        context = self.rho_attn(summary).unsqueeze(1).expand(-1, mask.shape[1], -1)
        keys = self.W_k(torch.cat([elements, context], -1))
        keys = keys.view(*keys.shape[:2], self.n_heads, self.dot_prod_dim)
        scores = torch.einsum("bnhd,hd->bnh", keys, self.W_q) / math.sqrt(
            self.dot_prod_dim
        )
        scores = scores.masked_fill(~mask.unsqueeze(-1), -1e9)
        if self.training and self.attn_dropout > 0:
            drop = torch.rand_like(scores) < self.attn_dropout
            scores = scores - 1e9 * drop
        attn = torch.softmax(scores, dim=1) * weight  # padding gets no weight
        heads = torch.einsum("bnh,bnl->bhl", attn, enc)  # weighted sum per head
        return self.rho(heads.reshape(heads.shape[0], -1))


class SeFTClassifier(TimeAwareTorchClassifier):
    """SeFT-Attn with the scikit-learn API (see TimeAwareTorchClassifier).

    The network uses the defaults of the authors' code; training uses the same
    defaults as pyrregular's other neural models (batch size 32, up to 1000
    epochs, early stopping with patience 50, best epoch restored, Adam lr 1e-3).
    Not tuned per dataset.
    """

    _module_class = SeFTAttention

    def __init__(
        self,
        n_phi_layers=3,
        phi_width=32,
        phi_dropout=0.0,
        n_psi_layers=2,
        psi_width=64,
        psi_latent_width=128,
        dot_prod_dim=128,
        n_heads=4,
        attn_dropout=0.1,
        latent_width=128,
        n_rho_layers=3,
        rho_width=32,
        rho_dropout=0.0,
        max_timescale=100.0,
        n_positional_dims=4,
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
        self.n_phi_layers = n_phi_layers
        self.phi_width = phi_width
        self.phi_dropout = phi_dropout
        self.n_psi_layers = n_psi_layers
        self.psi_width = psi_width
        self.psi_latent_width = psi_latent_width
        self.dot_prod_dim = dot_prod_dim
        self.n_heads = n_heads
        self.attn_dropout = attn_dropout
        self.latent_width = latent_width
        self.n_rho_layers = n_rho_layers
        self.rho_width = rho_width
        self.rho_dropout = rho_dropout
        self.max_timescale = max_timescale
        self.n_positional_dims = n_positional_dims

    _NETWORK_PARAMS = (
        "n_phi_layers",
        "phi_width",
        "phi_dropout",
        "n_psi_layers",
        "psi_width",
        "psi_latent_width",
        "dot_prod_dim",
        "n_heads",
        "attn_dropout",
        "latent_width",
        "n_rho_layers",
        "rho_width",
        "rho_dropout",
        "max_timescale",
        "n_positional_dims",
    )

    def _module_params(self):
        return {name: getattr(self, name) for name in self._NETWORK_PARAMS}


seft_pipeline = SeFTClassifier()
"""This pipeline applies SeFT-Attn. It needs the times: give it
``to_dense(concatenate_time=True)``."""
