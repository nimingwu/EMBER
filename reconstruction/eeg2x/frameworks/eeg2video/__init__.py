"""EEG-to-Video framework (Scheme D + AnimateDiff): pluggable encoders.

Shares the encoder contract with the image framework; the target space here is
a CLIP text context ``[B, T_text, D_text]`` handed to AnimateDiff, while the
image framework predicts a CLIP image embedding handed to SDXL.

**Imports are lazy**: ``core.config`` snapshots directory environment variables
at import time, and the caller (``pipeline._set_track_env``) sets those
variables before importing the model, so ``.model`` is exposed through
``__getattr__``.
"""
from __future__ import annotations

__all__ = ["EEG2VideoModel"]


def __getattr__(name: str):
    if name == "EEG2VideoModel":
        from .model import EEG2VideoModel

        return EEG2VideoModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
