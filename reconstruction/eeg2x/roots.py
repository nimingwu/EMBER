"""Machine-specific root directories, resolved from environment variables.

Every filesystem root used by the benchmark is described once here. Each root is
read from its environment variable when set, otherwise the default below applies.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

ENV_VARS: Dict[str, str] = {
    "data": "EMBER_DATA_ROOT",
    "models": "EMBER_MODEL_ROOT",
    "hf_cache": "EMBER_HF_CACHE",
    "nltk_data": "EMBER_NLTK_DATA",
    "shared_cache": "EMBER_SHARED_CACHE",
    "cuda": "EMBER_CUDA_HOME",
}

LEGACY_ENV_VARS: Dict[str, tuple[str, ...]] = {
    "hf_cache": ("EEG2X_HF_CACHE",),
    "nltk_data": ("EEG2X_NLTK_DATA",),
    "cuda": ("CUDA_HOME",),
}

DEFAULTS: Dict[str, str] = {
    "data": "",
    "models": "",
    "hf_cache": "",
    "nltk_data": "",
    "shared_cache": "",
    "cuda": "",
}


def root(name: str) -> Path:
    """Return one named root, with the environment taking precedence."""
    if name not in DEFAULTS:
        raise KeyError(f"unknown root {name!r}; known: {sorted(DEFAULTS)}")
    for variable in (ENV_VARS[name], *LEGACY_ENV_VARS.get(name, ())):
        value = os.environ.get(variable)
        if value:
            return Path(os.path.expandvars(os.path.expanduser(value)))
    return Path(DEFAULTS[name])


def data_root() -> Path:
    """Root that holds the dataset directories."""
    return root("data")


def models_root() -> Path:
    """Root that holds pretrained EEG encoders."""
    return root("models")


def hf_cache() -> Path:
    """Root of the HuggingFace cache."""
    return root("hf_cache")


def nltk_data() -> Path:
    """Root of the NLTK data directory."""
    return root("nltk_data")


def shared_cache() -> Path:
    """Root of the shared reconstruction cache."""
    return root("shared_cache")


__all__ = [
    "DEFAULTS",
    "ENV_VARS",
    "data_root",
    "hf_cache",
    "models_root",
    "nltk_data",
    "root",
    "shared_cache",
]
