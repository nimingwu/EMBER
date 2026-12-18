"""Word-level EEG feature baseline exporting the model classes and constants."""
from __future__ import annotations

from .model import (
    EEGToText, EEGToTextModule, WordLevelEncoder,
    MAX_WORDS, N_BANDS, N_CHANNELS, N_FEATURES,
)

__all__ = ["EEGToText", "EEGToTextModule", "WordLevelEncoder",
           "MAX_WORDS", "N_BANDS", "N_CHANNELS", "N_FEATURES"]
