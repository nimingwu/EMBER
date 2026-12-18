"""The EEG encoder contract and registry."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, runtime_checkable

import torch
from torch import Tensor, nn


@runtime_checkable
class EEGEncoder(Protocol):
    """The protocol that every EEG encoder implements."""

    feature_dim: int

    def forward(self, eeg: Tensor) -> Tensor:
        """``[B, C, T]`` -> ``[B, feature_dim]`` (pooled representation)."""
        ...

    def forward_tokens(self, eeg: Tensor) -> Tensor:
        """``[B, C, T]`` -> ``[B, T', feature_dim]`` (temporal representation)."""
        ...

    def pretrained_metadata(self) -> dict:
        """Pretraining source, weight hashes, channel names, etc., written into the
        checkpoint for provenance."""
        ...


class BaseEEGEncoder(nn.Module):
    """Convenience base class declaring ``feature_dim`` and default metadata.

    Subclasses implement ``forward`` for pooled features and may override
    ``forward_tokens`` to expose the temporal representation.
    """

    feature_dim: int

    def forward_tokens(self, eeg: Tensor) -> Tensor:
        raise NotImplementedError(
            f"{type(self).__name__} does not expose a token sequence; "
            "implement forward_tokens() before wiring this encoder into a "
            "task that needs temporal representations")

    def pretrained_metadata(self) -> dict:
        return {"pretrained_loaded": False}

    def extra_repr(self) -> str:
        return f"feature_dim={self.feature_dim}"


@dataclass(frozen=True)
class EncoderSpec:
    """The construction and metadata contract for an encoder.

    The ``builder`` signature is uniformly
    ``builder(n_chans, n_samples, config) -> nn.Module``; concrete arguments are
    pulled from ``config`` by each encoder itself (e.g. channel names, weight cache
    path).
    """

    name: str
    builder: Callable[..., nn.Module]
    feature_dim: int | None

    learning_rate: float | None = None


    learning_rate_datasets: tuple[str, ...] | None = None
    required_packages: tuple[str, ...] = ()
    needs_channel_names: bool = False


    h5_encoder: str | None = None
    description: str = ""

    def learning_rate_for(self, dataset: str) -> float | None:
        """The learning-rate override actually in effect on this dataset; ``None``
        means the framework default."""
        if self.learning_rate is None:
            return None
        if self.learning_rate_datasets is None:
            return self.learning_rate
        return self.learning_rate if dataset in self.learning_rate_datasets else None

    def require_packages(self) -> None:
        """Raise ``RuntimeError`` when a package in ``required_packages`` is missing."""
        import importlib.util

        missing = [p for p in self.required_packages
                   if importlib.util.find_spec(p) is None]
        if missing:
            raise RuntimeError(
                f"encoder {self.name!r} needs package(s) {missing} which are not "
                "installed in this environment. See environments/README.md and "
                "install the matching requirements file.")


def build(spec: EncoderSpec, n_chans: int, n_samples: int,
          config: dict | None = None, **extra) -> nn.Module:
    """Build an encoder from the spec and validate its declared ``feature_dim``."""
    spec.require_packages()
    cfg = dict(config or {})
    cfg.update(extra)
    if spec.needs_channel_names and not cfg.get("channel_names"):
        raise ValueError(
            f"encoder {spec.name!r} needs explicit channel_names (it maps HDF5 "
            "channel names onto its own montage)")
    model = spec.builder(n_chans=n_chans, n_samples=n_samples, config=cfg)
    for attr in ("feature_dim",):
        if not hasattr(model, attr):
            raise TypeError(
                f"encoder {spec.name!r} built {type(model).__name__} without "
                f"{attr!r}; every encoder must declare it")
    return model


__all__ = [
    "BaseEEGEncoder",
    "EEGEncoder",
    "EncoderSpec",
    "build",
]
