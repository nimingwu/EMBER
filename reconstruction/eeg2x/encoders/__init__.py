"""Encoder registry shared across tasks.

Each encoder is described by an :class:`~eeg2x.encoders.base.EncoderSpec`;
``resolve`` maps aliases to canonical names and ``build`` constructs a module.
"""
from __future__ import annotations

from typing import Dict, Mapping

from torch import nn

from .base import BaseEEGEncoder, EEGEncoder, EncoderSpec, build as _build


from . import atm_s, enigma, labram, luna, reve


ENCODERS: Dict[str, EncoderSpec] = {
    spec.name: spec
    for spec in (
        atm_s.SPEC,
        labram.SPEC,
        reve.SPEC,
        luna.SPEC,
        enigma.SPEC,
    )
}


ALIASES: Mapping[str, str] = {
    "atm": "atm_s",
    "enigma": "enigma_cnn",
}


def resolve(name: str) -> EncoderSpec:
    """Resolve an alias to its canonical ``EncoderSpec``; raises ``KeyError`` when
    the name is unknown."""
    canonical = ALIASES.get(str(name), str(name))
    if canonical not in ENCODERS:
        raise KeyError(
            f"unknown encoder {name!r}; available: {sorted(ENCODERS)} "
            f"(aliases: {sorted(ALIASES)})")
    return ENCODERS[canonical]


def build(name: str, *, n_chans: int, n_samples: int,
          config: dict | None = None) -> nn.Module:
    """Build an encoder from the registry."""
    return _build(resolve(name), n_chans=n_chans, n_samples=n_samples, config=config)


def list_encoders() -> list[str]:
    return sorted(ENCODERS)


__all__ = [
    "ALIASES",
    "ENCODERS",
    "BaseEEGEncoder",
    "EEGEncoder",
    "EncoderSpec",
    "build",
    "list_encoders",
    "resolve",
]
