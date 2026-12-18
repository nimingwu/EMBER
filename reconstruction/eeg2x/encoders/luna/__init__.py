"""LUNA encoder package: spec, learning-rate override and lazy builder."""
from __future__ import annotations

from torch import nn

from ..base import EncoderSpec




CONFIG_KEYS = (
    "sampling_rate", "channel_names", "repo_id", "weight_filename",
    "cache_dir", "revision", "local_files_only", "freeze",
)


LUNA_LEARNING_RATE = 1e-4
LUNA_LEARNING_RATE_DATASETS = ("thingseeg",)


def _builder(*, n_chans: int, n_samples: int, config: dict) -> nn.Module:
    from .encoder import LunaEncoder

    kwargs = {k: config[k] for k in CONFIG_KEYS if k in config}
    return LunaEncoder(n_chans=n_chans, n_samples=n_samples, **kwargs)


SPEC = EncoderSpec(
    name="luna",
    builder=_builder,
    feature_dim=256,
    learning_rate=LUNA_LEARNING_RATE,
    learning_rate_datasets=LUNA_LEARNING_RATE_DATASETS,
    required_packages=("rotary_embedding_torch", "timm", "mne"),
    needs_channel_names=True,
    description="Pretrained LUNA-Base with official 3D electrode positions and "
                "attention pooling; requires 256 Hz plus explicit right padding. "
                "Uses the framework recipe; only the ThingsEEG learning rate is "
                "overridden to 1e-4.",
)

__all__ = [
    "LUNA_LEARNING_RATE", "LUNA_LEARNING_RATE_DATASETS", "SPEC", "build",
]


def build(*, n_chans: int, n_samples: int, config: dict):
    """Construct LUNA, importing the implementation lazily."""
    return _builder(n_chans=n_chans, n_samples=n_samples, config=config)
