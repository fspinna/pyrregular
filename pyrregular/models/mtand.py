"""mTAND: Multi-Time Attention Networks for irregularly sampled time series.

Shukla, S. N., & Marlin, B. M. (2021). Multi-Time Attention Networks for
Irregularly Sampled Time Series. ICLR 2021.

This is the mTAND-Enc classifier (``enc_mtan_classif``): a learned time
embedding, multi-time attention from the observed timestamps to a fixed grid of
reference points, a GRU over the reference points and an MLP head. It uses the
real timestamps: give it ``X, _ = da.irr.to_dense(concatenate_time=True)``.

The module code is adapted from the authors' implementation,
https://github.com/reml-lab/mTAN (src/models.py), released under this license:

    MIT License

    Copyright (c) 2020 Satya Narayan Shukla

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

Changes from the original module: any number of classes instead of 2; tensors
stay on the module's device (no round trip through the CPU); the fixed sinusoidal
embedding is kept for completeness but the default, as in the paper's mTAND-Enc
runs, is the learned one. Differences in the data handling (done by
TimeAwareTorchClassifier): values are min-max scaled with the training data only
(the original used the whole dataset), and times are divided by the longest
training duration (the original divided by the maximum time of each batch).
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from pyrregular.models._torch_base import TimeAwareTorchClassifier


class MultiTimeAttention(nn.Module):
    def __init__(self, input_dim, nhidden=16, embed_time=16, num_heads=1):
        super().__init__()
        assert embed_time % num_heads == 0
        self.embed_time = embed_time
        self.embed_time_k = embed_time // num_heads
        self.h = num_heads
        self.dim = input_dim
        self.nhidden = nhidden
        self.linears = nn.ModuleList(
            [
                nn.Linear(embed_time, embed_time),
                nn.Linear(embed_time, embed_time),
                nn.Linear(input_dim * num_heads, nhidden),
            ]
        )

    def attention(self, query, key, value, mask=None):
        """Scaled dot-product attention, separately for every input channel."""
        dim = value.size(-1)
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        scores = scores.unsqueeze(-1).repeat_interleave(dim, dim=-1)
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(-3) == 0, -1e9)
        p_attn = F.softmax(scores, dim=-2)
        return torch.sum(p_attn * value.unsqueeze(-3), -2), p_attn

    def forward(self, query, key, value, mask=None):
        batch, seq_len, dim = value.size()
        if mask is not None:
            mask = mask.unsqueeze(1)  # same mask for all heads
        value = value.unsqueeze(1)
        query, key = [
            lin(x).view(x.size(0), -1, self.h, self.embed_time_k).transpose(1, 2)
            for lin, x in zip(self.linears, (query, key))
        ]
        x, _ = self.attention(query, key, value, mask)
        x = x.transpose(1, 2).contiguous().view(batch, -1, self.h * dim)
        return self.linears[-1](x)


class MTANDEncoderClassifier(nn.Module):
    """enc_mtan_classif from the original code, for ``n_classes`` classes.

    ``x``: (batch, n_steps, 2 * input_dim), values then observation mask.
    ``t``: (batch, n_steps), times scaled to about [0, 1].
    """

    def __init__(
        self,
        input_dim,
        n_classes=2,
        num_ref_points=128,
        nhidden=128,
        embed_time=128,
        num_heads=1,
        learn_emb=True,
        freq=10.0,
    ):
        super().__init__()
        assert embed_time % num_heads == 0
        self.freq = freq
        self.embed_time = embed_time
        self.learn_emb = learn_emb
        self.dim = input_dim
        self.nhidden = nhidden
        self.register_buffer("query", torch.linspace(0, 1.0, num_ref_points))
        self.att = MultiTimeAttention(2 * input_dim, nhidden, embed_time, num_heads)
        self.classifier = nn.Sequential(
            nn.Linear(nhidden, 300),
            nn.ReLU(),
            nn.Linear(300, 300),
            nn.ReLU(),
            nn.Linear(300, n_classes),
        )
        self.enc = nn.GRU(nhidden, nhidden)
        if learn_emb:
            self.periodic = nn.Linear(1, embed_time - 1)
            self.linear = nn.Linear(1, 1)

    def learn_time_embedding(self, tt):
        tt = tt.unsqueeze(-1)
        out2 = torch.sin(self.periodic(tt))
        out1 = self.linear(tt)
        return torch.cat([out1, out2], -1)

    def time_embedding(self, pos, d_model):
        pe = torch.zeros(pos.shape[0], pos.shape[1], d_model, device=pos.device)
        position = 48.0 * pos.unsqueeze(2)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, device=pos.device)
            * -(np.log(self.freq) / d_model)
        )
        pe[:, :, 0::2] = torch.sin(position * div_term)
        pe[:, :, 1::2] = torch.cos(position * div_term)
        return pe

    def forward(self, x, t):
        mask = x[:, :, self.dim :]
        mask = torch.cat((mask, mask), 2)
        if self.learn_emb:
            key = self.learn_time_embedding(t)
            query = self.learn_time_embedding(self.query.unsqueeze(0))
        else:
            key = self.time_embedding(t, self.embed_time)
            query = self.time_embedding(self.query.unsqueeze(0), self.embed_time)
        out = self.att(query, key, x, mask)
        out = out.permute(1, 0, 2)
        _, out = self.enc(out)
        return self.classifier(out.squeeze(0))


class MTANDClassifier(TimeAwareTorchClassifier):
    """mTAND-Enc with the scikit-learn API (see TimeAwareTorchClassifier).

    The network follows the authors' mTAND-Enc command for PhysioNet: 128
    reference points, 128 hidden units, time embedding of size 128, one head,
    learned time embedding. Training uses the same defaults as pyrregular's other
    neural models (batch size 32, up to 1000 epochs, early stopping with patience
    50 on the validation loss, best epoch restored) and Adam's usual lr 1e-3. The
    authors' lr 1e-4 for 200 epochs suits PhysioNet's 8000 series but stops long
    before learning on small datasets. Not tuned per dataset.
    """

    _module_class = MTANDEncoderClassifier

    def __init__(
        self,
        num_ref_points=128,
        nhidden=128,
        embed_time=128,
        num_heads=1,
        learn_emb=True,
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
        self.num_ref_points = num_ref_points
        self.nhidden = nhidden
        self.embed_time = embed_time
        self.num_heads = num_heads
        self.learn_emb = learn_emb

    def _module_params(self):
        return dict(
            num_ref_points=self.num_ref_points,
            nhidden=self.nhidden,
            embed_time=self.embed_time,
            num_heads=self.num_heads,
            learn_emb=self.learn_emb,
        )


mtand_pipeline = MTANDClassifier()
"""This pipeline applies mTAND-Enc. It needs the times: give it
``to_dense(concatenate_time=True)``."""
