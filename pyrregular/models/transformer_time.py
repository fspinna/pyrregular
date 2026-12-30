"""Transformer encoder with a continuous-time encoding.

Vaswani, A., et al. (2017). Attention Is All You Need. NeurIPS.

The standard Transformer baseline for irregular time series: each timestamp of a
series is a token made of its values and observation mask, and the position of
the token is its real time instead of its index. The time is encoded with one
linear and several learned periodic functions (as in mTAND and Time2Vec:
Kazemi et al., 2019), the tokens go through a Transformer encoder, and the
class comes from the mean of the outputs over the observed timestamps. Give it
``X, _ = da.irr.to_dense(concatenate_time=True)``.

Attention compares every pair of timestamps, so memory grows with the square of
the series length: it is not meant for series with tens of thousands of steps.
"""

import torch
from torch import nn

from pyrregular.models._torch_base import TimeAwareTorchClassifier


class TimeTransformer(nn.Module):
    """``x``: (batch, n_steps, 2 * input_dim), values then mask; ``t``: (batch, n_steps)."""

    def __init__(
        self,
        input_dim,
        n_classes=2,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ffn=128,
        dropout=0.1,
    ):
        super().__init__()
        self.dim = input_dim
        self.embed = nn.Linear(2 * input_dim, d_model)
        self.time_linear = nn.Linear(1, 1)
        self.time_periodic = nn.Linear(1, d_model - 1)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_ffn, dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(
            layer, n_layers, enable_nested_tensor=False
        )
        self.out = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x, t):
        valid = x[:, :, self.dim :].sum(-1) > 0  # timestamps with an observation
        # a series with no observation at all still needs one token to attend to
        valid = valid | (
            ~valid.any(dim=1, keepdim=True)
            & (torch.arange(x.shape[1], device=x.device) == 0)
        )
        time = t.unsqueeze(-1)
        encoding = torch.cat(
            [self.time_linear(time), torch.sin(self.time_periodic(time))], dim=-1
        )
        hidden = self.encoder(self.embed(x) + encoding, src_key_padding_mask=~valid)
        weights = valid.unsqueeze(-1).float()
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1)
        return self.out(pooled)


class TransformerTimeClassifier(TimeAwareTorchClassifier):
    """Transformer encoder on the real timestamps, with the scikit-learn API.

    Training uses the same defaults as the other neural models (batch size 32, up
    to 1000 epochs, early stopping with patience 50, best epoch restored, Adam lr
    1e-3). Not tuned.
    """

    _module_class = TimeTransformer

    def __init__(
        self,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ffn=128,
        dropout=0.1,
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
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ffn = d_ffn
        self.dropout = dropout

    def _module_params(self):
        return dict(
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            d_ffn=self.d_ffn,
            dropout=self.dropout,
        )


transformer_time_pipeline = TransformerTimeClassifier()
"""This pipeline applies a Transformer encoder on the real timestamps. It needs
the times: give it ``to_dense(concatenate_time=True)``."""
