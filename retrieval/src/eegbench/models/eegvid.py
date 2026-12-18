"""EEGVid task-specific model (arXiv:2505.21385).

The paper ships no code; this follows the reproduction in
``papers/EEG2X-Benchmark-v5-clean``.  Encoder = channel GAT + temporal conv;
head = a single Linear at the benchmark target dimension (the paper's 1024-d
psi layer and its L2 normalization are not kept).
"""

from __future__ import annotations

import torch
from einops import rearrange
from einops.layers.torch import Rearrange
from torch import Tensor, nn

from neuraltrain.models.base import BaseBrainModelConfig


def _channel_edge_index(n_channels: int) -> Tensor:
    pairs = [(i, j) for i in range(n_channels) for j in range(n_channels) if i != j]
    return torch.tensor(pairs, dtype=torch.long).t().contiguous()


class ChannelGraphAttention(nn.Module):
    def __init__(self, n_channels: int, n_samples: int, dropout: float = 0.3):
        super().__init__()
        from torch_geometric.nn import GATConv

        self.n_channels = int(n_channels)
        self.conv = GATConv(in_channels=n_samples, out_channels=n_samples, heads=1)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("edge_index", _channel_edge_index(self.n_channels))

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, _ = x.shape
        if channels != self.n_channels:
            raise ValueError(f"expected {self.n_channels} channels, got {channels}")
        nodes = rearrange(x, "b c t -> (b c) t")
        nodes = self.conv(nodes, self.edge_index)
        x = rearrange(nodes, "(b c) t -> b 1 c t", b=batch)
        return self.dropout(x)


class TemporalConvBranch(nn.Module):
    def __init__(self, n_channels: int, emb_size: int = 40, dropout: float = 0.5):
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
        return (n_samples - 25 + 1 - 51) // 5 + 1

    def forward(self, x: Tensor) -> Tensor:
        x = self.projection(self.tsconv(x))
        return rearrange(x, "b t e -> b (t e)")


class EEGVidEncoder(nn.Module):
    def __init__(
        self,
        n_chans: int,
        n_samples: int,
        emb_size: int = 40,
        gat_dropout: float = 0.3,
        conv_dropout: float = 0.5,
    ):
        super().__init__()
        self.n_chans = int(n_chans)
        self.n_samples = int(n_samples)
        self.gat = ChannelGraphAttention(self.n_chans, self.n_samples, gat_dropout)
        self.temporal = TemporalConvBranch(self.n_chans, emb_size, conv_dropout)
        tokens = self.temporal.n_tokens(self.n_samples)
        if tokens <= 0:
            raise ValueError(
                f"EEGVid needs at least 76 samples, got n_samples={self.n_samples}"
            )
        self.feature_dim = int(emb_size * tokens)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[1] != self.n_chans:
            raise ValueError(f"EEGVid expects [batch, {self.n_chans}, T], got {tuple(x.shape)}")
        return self.temporal(self.gat(x))


class EEGVidModel(nn.Module):
    def __init__(
        self,
        *,
        n_chans: int,
        n_samples: int,
        n_outputs: int,
        emb_size: int = 40,
        gat_dropout: float = 0.3,
        conv_dropout: float = 0.5,
    ):
        super().__init__()
        self.encoder = EEGVidEncoder(
            n_chans=n_chans,
            n_samples=n_samples,
            emb_size=emb_size,
            gat_dropout=gat_dropout,
            conv_dropout=conv_dropout,
        )
        self.head = nn.Linear(self.encoder.feature_dim, int(n_outputs))

    def forward(self, eeg: Tensor) -> Tensor:
        return self.head(self.encoder(eeg))


class EEGVid(BaseBrainModelConfig):
    """Config for the EEGVid task-specific model."""

    emb_size: int = 40
    gat_dropout: float = 0.3
    conv_dropout: float = 0.5

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
        frequency: float | None = None,
    ) -> nn.Module:
        if n_outputs is None:
            raise ValueError("EEGVid is task-specific and requires n_outputs")
        return EEGVidModel(
            n_chans=n_spatial_locations,
            n_samples=n_temporal_samples,
            n_outputs=n_outputs,
            emb_size=self.emb_size,
            gat_dropout=self.gat_dropout,
            conv_dropout=self.conv_dropout,
        )


__all__ = ["EEGVid", "EEGVidModel", "EEGVidEncoder"]
