"""Only-CLIP projection layer: a single ``Linear(D, D)``.

The module subclasses ``nn.Linear`` directly, so the checkpoint keys are the
top-level ``weight`` / ``bias`` with no nested prefix.
"""
from __future__ import annotations

from torch import nn


class EEGToImageProjection(nn.Linear):
    """One affine map over the embedding, with no hidden layers or normalization."""

    embedding_dim = 1024

    def __init__(self) -> None:
        super().__init__(
            in_features=self.embedding_dim,
            out_features=self.embedding_dim,
            bias=True,
        )


__all__ = ["EEGToImageProjection"]
