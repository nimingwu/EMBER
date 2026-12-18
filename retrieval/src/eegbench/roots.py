"""Machine-specific root directories for the retrieval component."""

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
    "eegbench": "EMBER_EEGBENCH_ROOT",
}

LEGACY_ENV_VARS: Dict[str, tuple[str, ...]] = {
    "hf_cache": ("EEG2X_HF_CACHE",),
    "nltk_data": ("EEG2X_NLTK_DATA",),
    "eegbench": ("EEG2X_EEGBENCH_ROOT",),
}

DEFAULTS: Dict[str, str] = {
    "data": "",
    "models": "",
    "hf_cache": "",
    "nltk_data": "",
    "shared_cache": "",
    "eegbench": "",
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


def expand(value: str) -> str:
    """Expand ``${EMBER_*}`` placeholders and the environment in one path."""
    if not isinstance(value, str):
        return value
    for variable in ENV_VARS.values():
        placeholder = "${" + variable + "}"
        if placeholder in value:
            for name, env in ENV_VARS.items():
                if env == variable:
                    value = value.replace(placeholder, str(root(name)))
    return os.path.expandvars(os.path.expanduser(value))


__all__ = ["DEFAULTS", "ENV_VARS", "expand", "root"]
