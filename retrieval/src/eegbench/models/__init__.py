"""Local task-specific models added to EEGBench.

All four are built from the dataset's native (C, T) geometry, matching the
benchmark's existing task-specific models.  Only GLIM has an internal channel
constraint (attention heads), handled by padding channels inside the model.
"""

from __future__ import annotations

from .atm_s import ATM_S
from .eegvid import EEGVid
from .enigma import ENIGMA
from .glim import GLIM

LOCAL_MODEL_NAMES = ("atm_s", "enigma", "glim", "eegvid")




LOCAL_WRAPPERS = {
    "atm_s": None,
    "enigma": None,
    "glim": {"aggregation": "mean", "probe_config": "linear"},
    "eegvid": None,
}


def build_local_model_config(name: str, num_subjects: int = 0):
    """Instantiate the local config for *name*."""
    if name == "atm_s":
        return ATM_S(num_subjects=int(num_subjects))
    if name == "enigma":
        return ENIGMA(num_subjects=int(num_subjects))
    if name == "glim":
        return GLIM()
    if name == "eegvid":
        return EEGVid()
    raise KeyError(f"Unknown local model {name!r}; known: {LOCAL_MODEL_NAMES}")


__all__ = ["LOCAL_MODEL_NAMES", "LOCAL_WRAPPERS", "build_local_model_config"]
