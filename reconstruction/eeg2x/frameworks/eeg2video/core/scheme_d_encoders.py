"""Scheme D with a swappable EEG encoder.

The predictor is an encoder backbone plus a projection head to the CLIP text
context ``[B, T_text, D_text]``. This module generalises the encoder slot, so
LaBraM / REVE / LUNA can take the place of EEGNet without touching the training
loop, the loss, the CLIP targets or the AnimateDiff generator.

Window geometry
---------------
An encoder's window geometry follows the patch size fixed during pretraining;
the per-encoder values live in ``ENCODER_WINDOW_SPECS`` below. The geometry is
stored in the HDF5 by the loader
(:data:`core.preprocessing_profiles.SEED_DV_ENCODER_WINDOWS`) and read back
here, so loader and model agree.

Aggregation
-----------
Every window of a clip is encoded independently and the resulting feature
vectors are averaged, so one clip maps to one semantic embedding regardless of
how many windows the encoder's patch size produces.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
from torch import nn

from .scheme_d import (
    CLIP_HIDDEN_SIZE,
    CLIP_SEQUENCE_LENGTH,
    SchemeDSemanticPredictor,
)

def _build_encoder(*args, **kwargs):
    """``model.encoders.build_encoder``, imported on first use.

    The lazy import avoids an import cycle with the package ``__init__``.
    """

    from .encoders import build_encoder

    return build_encoder(*args, **kwargs)




ENCODER_WINDOW_SPECS: Dict[str, Dict[str, int]] = {
    "eegnet": {"window_samples": 100, "stride_samples": 50, "n_windows": 7},
    "labram": {"window_samples": 200, "stride_samples": 100, "n_windows": 3},
    "reve": {"window_samples": 200, "stride_samples": 100, "n_windows": 3},
    "luna": {"window_samples": 240, "stride_samples": 120, "n_windows": 3},




    "eegvid_nice": {"window_samples": 400, "stride_samples": 400, "n_windows": 1},
}



PREPROCESSED_ENCODERS = ("labram", "luna")


def windows_from_epoch(epochs: np.ndarray, spec: Dict[str, int]) -> np.ndarray:
    """``(n, C, T)`` clip -> ``(n, n_windows, C, window_samples)``.

    Fixed stride, whole windows only, no padding; the geometry comes from
    ``spec``.
    """

    window = int(spec["window_samples"])
    stride = int(spec["stride_samples"])
    expected = int(spec["n_windows"])
    starts = np.arange(0, epochs.shape[-1] - window + 1, stride)
    if len(starts) != expected:
        raise ValueError(
            f"window spec {spec} yields {len(starts)} windows from "
            f"{epochs.shape[-1]} samples, expected {expected}"
        )
    return np.stack(
        [epochs[..., s:s + window] for s in starts], axis=1
    ).astype(np.float32)


class SchemeDEncoderPredictor(nn.Module):
    """An encoder backbone plus projection head, in place of EEGNet.

    Drop-in for :class:`~eeg2video_core.scheme_d.SchemeDSemanticPredictor`:
    same input contract ``[B, n_windows, C, window_samples]``, same output
    contract ``[B, T_text, D_text]``, same MSE objective against frozen CLIP
    text embeddings.

    ``encoder="eegnet"`` with the reference window geometry uses
    :class:`SchemeDSemanticPredictor` directly.
    """

    def __init__(
        self,
        encoder: str = "eegnet",
        n_chans: int = 62,
        window_spec: Optional[Dict[str, int]] = None,
        channel_names: Optional[Sequence[str]] = None,
        input_clip: Optional[float] = None,
    ) -> None:
        super().__init__()
        if encoder not in ENCODER_WINDOW_SPECS:
            raise KeyError(
                f"unknown encoder {encoder!r}; expected one of "
                f"{list(ENCODER_WINDOW_SPECS)}"
            )
        self.encoder_name = encoder
        spec = dict(window_spec or ENCODER_WINDOW_SPECS[encoder])
        self.window_spec = spec
        self.n_chans = int(n_chans)
        self.n_windows = int(spec["n_windows"])
        self.window_samples = int(spec["window_samples"])

        self.input_clip = float(input_clip) if input_clip else 0.0






        paper_geometry = (
            self.n_windows, self.n_chans, self.window_samples
        ) == (7, 62, 100)
        if encoder == "eegnet" and paper_geometry:

            self.baseline = SchemeDSemanticPredictor()
            self.backbone = self.baseline.eegnet
            self.projection = self.baseline.projection
            self.feature_dim = int(self.baseline.eegnet.feature_dim)
            self._uses_baseline = True
            return

        self._uses_baseline = False
        self.baseline = None
        self.backbone = _build_encoder(
            encoder, n_chans=self.n_chans, n_samples=self.window_samples,
            channel_names=list(channel_names) if channel_names else None,
        )
        self.feature_dim = int(self.backbone.feature_dim)
        self.projection = nn.Sequential(
            nn.Linear(self.feature_dim, CLIP_SEQUENCE_LENGTH * CLIP_HIDDEN_SIZE)
        )

    def forward(self, eeg_windows: torch.Tensor) -> torch.Tensor:
        if self._uses_baseline:
            return self.baseline(eeg_windows)
        if eeg_windows.ndim != 4:
            raise ValueError(
                f"expected [B,{self.n_windows},{self.n_chans},"
                f"{self.window_samples}], got {tuple(eeg_windows.shape)}"
            )
        if tuple(eeg_windows.shape[1:]) != (
            self.n_windows, self.n_chans, self.window_samples
        ):
            raise ValueError(
                f"expected [B,{self.n_windows},{self.n_chans},"
                f"{self.window_samples}], got {tuple(eeg_windows.shape)}"
            )
        if self.input_clip > 0:
            eeg_windows = eeg_windows.clamp(-self.input_clip, self.input_clip)
        batch = eeg_windows.shape[0]
        flat = eeg_windows.reshape(
            batch * self.n_windows, self.n_chans, self.window_samples
        )
        features = self.backbone(flat).reshape(batch, self.n_windows, -1)
        clip_feature = features.mean(dim=1)
        return self.projection(clip_feature).reshape(
            batch, CLIP_SEQUENCE_LENGTH, CLIP_HIDDEN_SIZE
        )

    def describe(self) -> Dict[str, Any]:
        return {
            "encoder": self.encoder_name,
            "feature_dim": self.feature_dim,
            "window_samples": self.window_samples,
            "stride_samples": int(self.window_spec["stride_samples"]),
            "n_windows": self.n_windows,
            "n_chans": self.n_chans,
            "input_clip": self.input_clip,
            "window_aggregation": "mean over windows",
            "loss": "torch.nn.functional.mse_loss",
        }


def build_predictor(encoder: str, **kwargs) -> SchemeDEncoderPredictor:
    """Factory used by the training loop to stay encoder-agnostic."""

    return SchemeDEncoderPredictor(encoder=encoder, **kwargs)
