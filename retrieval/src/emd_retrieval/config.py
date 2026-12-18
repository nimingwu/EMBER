"""EMD-specific paths and fixed retrieval protocol; no model implementation."""

from __future__ import annotations
from pathlib import Path
import yaml
from eegbench.config import CLASSIC_MODELS, FOUNDATION_MODELS


def load(path: str | Path) -> dict:
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if cfg.get("schema_version") != 1 or cfg.get("dataset_id") != "emd":
        raise ValueError("Expected EMD schema_version 1")
    models = cfg["models"]
    if (
        not models
        or len(set(models)) != len(models)
        or set(models) - set(CLASSIC_MODELS + FOUNDATION_MODELS)
    ):
        raise ValueError("Unknown or duplicate NeuralBench model")
    if not cfg["seeds"] or len(set(cfg["seeds"])) != len(cfg["seeds"]):
        raise ValueError("Seeds must be nonempty and unique")
    data = cfg["data"]
    expected = (
        data["subjects"],
        data["sessions"],
        data["videos"],
        data["published_train_videos"],
        data["released_frequency"],
        data["released_channels"],
    )
    if expected != (6, 8, 1102, 1000, 500, 127):
        raise ValueError("Config differs from the mounted EMD author release")
    if (
        data["eeg_window_start"],
        data["eeg_window_duration"],
        data["video_feature_frequency"],
        data["video_feature_frames"],
        data["video_feature_dim"],
    ) != (0.0, 3.0, 4, 64, 1408):
        raise ValueError("Config differs from the EMD 3-second NeuralBench video protocol")
    if cfg["training"]["foundation_input"] != "source_then_resample":
        raise ValueError("Foundation input must use the existing source_then_resample adapter")
    for key in ("dataset_root", "cache_root", "output_root", "upstream_root"):
        cfg[key] = str((path.parent / cfg[key]).resolve())
    cfg["datasets"] = {"emd": {"modality": "video"}}
    return cfg
