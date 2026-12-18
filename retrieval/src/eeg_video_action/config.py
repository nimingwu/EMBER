"""Configuration and fixed experiment protocol for the Single-shot adapter."""

from __future__ import annotations
from pathlib import Path
import yaml
from eegbench.config import CLASSIC_MODELS, FOUNDATION_MODELS


def load(path: str | Path) -> dict:
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if cfg.get("schema_version") != 1 or cfg.get("dataset_id") != "eeg_video_action":
        raise ValueError("Expected schema_version 1 and dataset_id eeg_video_action")
    models = cfg["models"]
    if (
        not models
        or len(set(models)) != len(models)
        or set(models) - set(CLASSIC_MODELS + FOUNDATION_MODELS)
    ):
        raise ValueError("Invalid or duplicate NeuralBench model")
    if not cfg["seeds"] or len(set(cfg["seeds"])) != len(cfg["seeds"]):
        raise ValueError("Experiment seeds must be nonempty and unique")
    data = cfg["data"]
    if data["retrieval_unit"] != "synchronised_window":
        raise ValueError("This adapter implements synchronised EEG-video windows")
    if data["preprocessing_frequency"] != 30 or data["window_seconds"] != 60:
        raise ValueError("Paper-aligned protocol requires 30 Hz and one-minute windows")
    if data["trim_seconds"] != 1:
        raise ValueError("Paper protocol discards one second at both edges")
    if data["expected_subjects"] != 19 or len(set(data["expected_video_ids"])) != 13:
        raise ValueError("Expected the released 19-subject, 13-video Single-shot subset")
    if cfg["training"]["foundation_input"] != "source_then_resample":
        raise ValueError("Foundation inputs must be resampled from the paper 30 Hz signal")
    for key in ("dataset_root", "cache_root", "output_root", "upstream_root"):
        cfg[key] = str((path.parent / cfg[key]).resolve())
    cfg["datasets"] = {cfg["dataset_id"]: {"modality": "video"}}
    return cfg
