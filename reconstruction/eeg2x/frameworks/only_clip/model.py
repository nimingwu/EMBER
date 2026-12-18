"""Only-CLIP framework model: encoder + single-layer Linear ATM head.

The encoder handed to the framework is any module satisfying
``eeg2x.encoders.EEGEncoder``; its output goes through a single
``Linear(feature_dim, D)`` to produce the embedding, which then enters the second
stage's ``Linear(D, D)`` projection.

``ATMProjector`` in this module serves the full ATM baseline.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ResidualAdd(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module

    def forward(self, value: Tensor) -> Tensor:
        return value + self.module(value)


class ATMProjector(nn.Sequential):
    def __init__(self, input_dim: int = 1440, output_dim: int = 1024):
        super().__init__(
            nn.Linear(input_dim, output_dim),
            ResidualAdd(nn.Sequential(
                nn.GELU(), nn.Linear(output_dim, output_dim), nn.Dropout(0.5))),
            nn.LayerNorm(output_dim),
        )


class ClipLoss(nn.Module):
    """Symmetric CLIP loss for a single-process run."""

    def forward(self, eeg_features: Tensor, image_features: Tensor,
                logit_scale: Tensor) -> Tensor:
        logits = logit_scale * eeg_features @ image_features.T
        labels = torch.arange(logits.shape[0], device=logits.device)
        return (F.cross_entropy(logits, labels) +
                F.cross_entropy(logits.T, labels)) / 2


def generation_alignment_loss(predicted: Tensor, target: Tensor,
                              logit_scale: Tensor, clip_loss: ClipLoss) -> Tensor:
    """Generation objective: weighted sum of the MSE and CLIP terms."""
    return (0.9 * F.mse_loss(predicted, target) * 10.0 +
            0.1 * clip_loss(predicted, target, logit_scale) * 10.0)


def retrieval_alignment_loss(predicted: Tensor, target: Tensor,
                             logit_scale: Tensor, clip_loss: ClipLoss) -> Tensor:
    return clip_loss(predicted, target, logit_scale)


class OnlyClipModel(nn.Module):
    """Encoder + ATM projection head + learnable temperature.

    ``encoder`` is any module satisfying the ``EEGEncoder`` protocol; its
    ``feature_dim`` determines the width of the projection head's first layer.
    **Swapping encoders = swapping this one attribute.**
    """

    embedding_dim = 1024

    def __init__(self, encoder: nn.Module):
        super().__init__()
        feature_dim = getattr(encoder, "feature_dim", None)
        if feature_dim is None:
            raise TypeError(
                f"{type(encoder).__name__} must declare feature_dim before it can "
                "feed the ATM projector")
        self.encoder = encoder
        self.encoder_name = getattr(encoder, "name", type(encoder).__name__)

        self.projector = nn.Linear(int(feature_dim), self.embedding_dim, bias=True)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.loss_func = ClipLoss()

    def forward(self, eeg: Tensor) -> Tensor:
        return self.projector(self.encoder(eeg))

    def extra_repr(self) -> str:
        return f"encoder={self.encoder_name}, input_dim={self.projector.in_features}"


__all__ = [
    "ATMProjector",
    "ClipLoss",
    "OnlyClipModel",
    "generation_alignment_loss",
    "retrieval_alignment_loss",
]
