"""NeuralBench amplitude transforms, without a second frequency filter.

Statistics belong to each source recording, not each trial or batch. Dataset
adapters provide the author-cleaned signal in volts and declare whether epoch
baseline subtraction has already cancelled its channel-wise centre.
"""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import RobustScaler, StandardScaler


def recording_statistics(signal: np.ndarray, *, baseline_corrected: bool) -> dict:
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Expected finite channel x time recording in volts")
    robust = RobustScaler().fit(values.T)
    standard = StandardScaler().fit(values.T)
    return {
        "median": robust.center_.tolist(),
        "iqr": robust.scale_.tolist(),
        "mean": standard.mean_.tolist(),
        "std": standard.scale_.tolist(),
        "baseline_corrected": bool(baseline_corrected),
    }


def normalise(eeg: np.ndarray, model: str, stats: dict) -> np.ndarray:
    if model == "labram":
        return eeg * 10000.0
    if model == "luna":
        return eeg
    centre, scale, limit = ("mean", "std", 15.0) if model == "reve" else ("median", "iqr", 20.0)
    denominator = np.asarray(stats[scale], dtype=np.float32)[:, None]
    if np.any(denominator <= 0):
        raise ValueError("Invalid channel normalization scale")
    offset = (
        0.0 if stats["baseline_corrected"] else np.asarray(stats[centre], dtype=np.float32)[:, None]
    )
    return np.clip((eeg - offset) / denominator, -limit, limit)
