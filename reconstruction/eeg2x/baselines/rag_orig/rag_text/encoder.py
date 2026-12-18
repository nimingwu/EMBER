"""EEG encoder: temporal-spatial conv net mapping EEG to a sentence-embedding space."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_DILATIONS = (1, 2, 4, 8)
DEFAULT_WIDTH = 64
DEFAULT_KERNEL = 9


class ResidualBlock(nn.Module):
    """Two Conv1d layers + BN + ELU + identity skip connection."""

    def __init__(self, width: int, kernel: int = 7, dropout: float = 0.0):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(width, width, kernel, padding=pad)
        self.bn1 = nn.BatchNorm1d(width)
        self.conv2 = nn.Conv1d(width, width, kernel, padding=pad)
        self.bn2 = nn.BatchNorm1d(width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        return F.elu(x + h)


class EEGChannelNetEncoder(nn.Module):
    """(B, C, T) EEG -> (B, out_dim) sentence embedding.

    ``forward`` L2-normalizes the output. The input layout is **(B, C, T)** (channels
    first); the caller transposes from the ``(T, C)`` layout delivered by
    ``ZuCoH5Dataset``, as ``dataset.py`` does.
    """

    def __init__(self, n_channels: int, n_times: int, out_dim: int = 768,
                 width: int = DEFAULT_WIDTH, kernel: int = DEFAULT_KERNEL,
                 dilations=DEFAULT_DILATIONS, n_res_blocks: int = 3,
                 dropout: float = 0.3):
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_times = int(n_times)
        self.out_dim = int(out_dim)



        self.temporal = nn.ModuleList([
            nn.Conv1d(self.n_channels, self.n_channels, kernel, dilation=d,
                      padding=d * (kernel - 1) // 2, groups=self.n_channels)
            for d in dilations
        ])
        self.temporal_bn = nn.BatchNorm1d(self.n_channels)


        self.spatial = nn.Conv2d(1, width, kernel_size=(self.n_channels, 1))
        self.spatial_bn = nn.BatchNorm2d(width)
        self.drop = nn.Dropout(dropout)


        self.blocks = nn.Sequential(*[ResidualBlock(width, dropout=dropout * 0.5)
                                      for _ in range(n_res_blocks)])


        self.proj = nn.Linear(width, self.out_dim)

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        """eeg: (B, C, T) float -> (B, out_dim) **L2-normalized** embedding."""
        if eeg.dim() != 3 or eeg.shape[1] != self.n_channels:
            raise ValueError(
                f"EEGChannelNetEncoder expects (B, {self.n_channels}, T), "
                f"got {tuple(eeg.shape)}")
        x = eeg.float()
        h = sum(conv(x) for conv in self.temporal)
        h = F.elu(self.temporal_bn(h))

        h = h.unsqueeze(1)
        h = F.elu(self.spatial_bn(self.spatial(h)))
        h = self.drop(h.squeeze(2))

        h = self.blocks(h)
        h = h.mean(dim=-1)
        return F.normalize(self.proj(h), dim=-1)


__all__ = ["EEGChannelNetEncoder", "ResidualBlock",
           "DEFAULT_DILATIONS", "DEFAULT_WIDTH", "DEFAULT_KERNEL"]
