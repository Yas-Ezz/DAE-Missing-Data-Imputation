"""Independent PyTorch implementation of inductive tabular masked autoencoding."""
import numpy as np
import torch
from torch import nn


def fit_range(raw, available):
    visible = np.where(available, raw, np.nan)
    if np.isnan(visible).all(axis=0).any():
        raise ValueError("Every training feature needs at least one available value")
    low, high = np.nanmin(visible, axis=0), np.nanmax(visible, axis=0)
    return low, high - low + 1e-8


def remask(available, fraction, rng):
    n = available.shape[1]
    keep_count = torch.minimum(available.sum(1) - 1, torch.full_like(available.sum(1), int(n*(1-fraction)))).clamp(min=0)
    order = torch.rand(available.shape, generator=rng).masked_fill(~available, 2).argsort(dim=1)
    ranks = order.argsort(dim=1)
    return available & (ranks < keep_count[:, None])


def objective(output, target, available, visible):
    hidden = available & ~visible
    components = [(output[mask] - target[mask]).square().mean() for mask in (hidden, visible) if mask.any()]
    return sum(components)


class MaskedTable(nn.Module):
    def __init__(self, features, width, heads, encoder_depth, decoder_depth, mlp_ratio):
        super().__init__()
        self.features = features
        self.embedding = nn.Linear(1, width)
        self.summary = nn.Parameter(torch.empty(1, 1, width))
        self.placeholder = nn.Parameter(torch.empty(1, 1, width))
        angle = torch.arange(features)[:, None] * (10000 ** (-torch.arange(width//2) / (width//2)))
        pos = torch.cat((angle.sin(), angle.cos()), dim=1)
        self.register_buffer("position", torch.cat((torch.zeros(1, width), pos)))
        self.encoder = self.blocks(width, heads, encoder_depth, mlp_ratio)
        self.bridge = nn.Linear(width, width)
        self.decoder = self.blocks(width, heads, decoder_depth, mlp_ratio)
        self.readout = nn.Linear(width, 1)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.summary, std=.02)
        nn.init.normal_(self.placeholder, std=.02)

    @staticmethod
    def blocks(width, heads, depth, ratio):
        layer = nn.TransformerEncoderLayer(width, heads, width*ratio, dropout=0, activation="gelu",
                                           batch_first=True, norm_first=True, layer_norm_eps=1e-6)
        return nn.TransformerEncoder(layer, depth, norm=nn.LayerNorm(width, eps=1e-6),
                                     enable_nested_tensor=False)

    def forward(self, values, visible):
        if values.ndim != 2 or values.shape[1] != self.features or visible.shape != values.shape:
            raise ValueError("Expected paired feature-value and observation matrices")
        batch = len(values)
        count = int(visible.sum(1).max())
        indices = torch.argsort(~visible, dim=1, stable=True)[:, :count]
        padding = ~visible.gather(1, indices)
        compact = values.gather(1, indices).masked_fill(padding, 0)
        tokens = self.embedding(compact.unsqueeze(-1)) + self.position[indices + 1]
        summary = self.summary.expand(batch, -1, -1)
        padding = torch.cat((torch.zeros_like(visible[:, :1]), padding), dim=1)
        encoded = self.bridge(self.encoder(torch.cat((summary, tokens), dim=1), src_key_padding_mask=padding))
        features = self.placeholder.expand(batch, self.features, -1).clone()
        row, token = torch.nonzero(~padding[:, 1:], as_tuple=True)
        features[row, indices[row, token]] = encoded[row, token+1]
        reconstructed = self.decoder(torch.cat((encoded[:, :1], features), dim=1) + self.position)
        return (self.readout(reconstructed[:, 1:]).squeeze(-1).tanh() + 1) * .5

