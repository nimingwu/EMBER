"""EEGVid's EEG encoder: a modified NICE network.

Pipeline: channel graph attention → temporal convolution branch → linear
projection → L2-normalised embedding.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange


DEFAULT_EMB_SIZE = 40

DEFAULT_FEATURE_DIM = 1024


def _channel_edge_index(n_channels: int) -> torch.Tensor:
    """Fully connected channel graph with no self loops, as ``(2, E)``.

    Registered by callers as a buffer so it follows the module's device, and
    built from the dataset's channel count.
    """

    pairs = [(i, j) for i in range(n_channels) for j in range(n_channels) if i != j]
    return torch.tensor(pairs, dtype=torch.long).t().contiguous()


class ChannelGraphAttention(nn.Module):
    """Graph attention across EEG channels.

    Each channel is a node whose feature vector is its whole time course, so the
    layer mixes information between channels while weighting them by relevance.
    """

    def __init__(self, n_channels: int, n_samples: int, dropout: float = 0.3):
        super().__init__()
        from torch_geometric.nn import GATConv

        self.n_channels = int(n_channels)
        self.conv = GATConv(in_channels=n_samples, out_channels=n_samples, heads=1)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("edge_index", _channel_edge_index(self.n_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        batch, channels, _ = x.shape
        if channels != self.n_channels:
            raise ValueError(
                f"expected {self.n_channels} channels, got {channels}")
        nodes = rearrange(x, "b c t -> (b c) t")
        nodes = self.conv(nodes, self.edge_index)
        x = rearrange(nodes, "(b c) t -> b 1 c t", b=batch)
        return self.dropout(x)


class TemporalConvBranch(nn.Module):
    """Temporal branch: temporal conv -> pool -> spatial conv."""

    def __init__(self, n_channels: int, emb_size: int = DEFAULT_EMB_SIZE,
                 dropout: float = 0.5):
        super().__init__()
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            nn.AvgPool2d((1, 51), (1, 5)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Conv2d(40, 40, (n_channels, 1), (1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Dropout(dropout),
        )
        self.projection = nn.Sequential(
            nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1)),
            Rearrange("b e (h) (w) -> b (h w) e"),
        )

    @staticmethod
    def n_tokens(n_samples: int) -> int:
        """Temporal positions surviving the temporal conv and average pool."""

        return (n_samples - 25 + 1 - 51) // 5 + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.tsconv(x)
        x = self.projection(x)
        return rearrange(x, "b t e -> b (t e)")


class EEGVidEncoder(nn.Module):
    """Modified NICE encoder: GAT -> temporal conv -> linear -> unit-norm vector.

    Follows the benchmark's encoder contract: ``forward((B, C, T)) ->
    (B, feature_dim)`` with a ``feature_dim`` attribute, so it can be dropped
    into any model that takes a swappable EEG encoder.
    """

    def __init__(self, n_chans: int, n_samples: int,
                 feature_dim: int = DEFAULT_FEATURE_DIM,
                 emb_size: int = DEFAULT_EMB_SIZE,
                 gat_dropout: float = 0.3, conv_dropout: float = 0.5):
        super().__init__()
        self.n_chans = int(n_chans)
        self.n_samples = int(n_samples)
        self.feature_dim = int(feature_dim)

        self.gat = ChannelGraphAttention(self.n_chans, self.n_samples, gat_dropout)
        self.temporal = TemporalConvBranch(self.n_chans, emb_size, conv_dropout)
        tokens = self.temporal.n_tokens(self.n_samples)
        if tokens <= 0:
            raise ValueError(
                f"n_samples={self.n_samples} is too short for the temporal "
                f"branch (it needs at least 76 samples)")
        self.projection = nn.Linear(emb_size * tokens, self.feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"expected (B, C, T), got {tuple(x.shape)}")
        if x.shape[1] != self.n_chans:
            raise ValueError(
                f"expected {self.n_chans} channels, got {x.shape[1]}")
        x = self.gat(x)
        x = self.temporal(x)
        x = self.projection(x)


        return F.normalize(x, dim=-1)


def build_eegvid_encoder(n_chans: int, n_samples: int, **kwargs) -> EEGVidEncoder:
    return EEGVidEncoder(n_chans=n_chans, n_samples=n_samples, **kwargs)
