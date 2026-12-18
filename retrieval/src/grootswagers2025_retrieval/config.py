"""Strict configuration for the 2025 infant RSVP image-retrieval benchmark."""

from __future__ import annotations

from pathlib import Path

import yaml


MODELS = {
    "shallow_fbcsp_net",
    "deep4net",
    "eegnet",
    "bdtcn",
    "atcnet",
    "eegconformer",
    "simpleconv_time_agg",
    "ctnet",
    "labram",
    "reve",
    "luna",
}
LOCAL_MODELS = {"atm_s", "enigma", "glim", "eegvid"}
ALL_MODELS = MODELS | LOCAL_MODELS


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if cfg.get("schema_version") != 1:
        raise ValueError("Expected schema_version: 1")
    if not cfg.get("models") or set(cfg["models"]) - ALL_MODELS:
        raise ValueError("Grootswagers2025 models must be a subset of the supported models")
    if len(cfg["models"]) != len(set(cfg["models"])):
        raise ValueError("Grootswagers2025 models must be unique")
    if cfg.get("seeds") != [33, 34, 35]:
        raise ValueError("Grootswagers2025 uses controlled seeds [33, 34, 35]")
    training = cfg.get("training", {})
    if (training.get("epochs"), training.get("patience")) != (50, 10):
        raise ValueError("Grootswagers2025 control protocol is fixed at 50 epochs / patience 10")
    if training.get("monitor") != "val/batch_top5_acc":
        raise ValueError("Checkpoint selection must monitor val/batch_top5_acc")
    data = cfg.get("data", {})
    if data.get("bandpass") not in (None, [], ()):
        raise ValueError(
            "Grootswagers2025 uses the author's preprocessed signal without an extra band-pass"
        )
    if tuple(data.get("epoch", ())) != (-0.1, 0.8) or data.get("baseline") is not None:
        raise ValueError("The author epoch is -0.1--0.8 s without a second baseline operation")
    if data.get("input_eeg_unit") != "uV":
        raise ValueError(
            "Author EEGLAB exports are expected in microvolts before NeuralBench V conversion"
        )
    for key in ("dataset_root", "cache_root", "output_root", "upstream_root"):
        cfg[key] = str((path.parent / cfg[key]).resolve())
    cfg["datasets"] = {cfg["dataset_id"]: {"modality": "image"}}
    cfg["config_path"] = str(path)
    return cfg


def cache_root(cfg: dict) -> Path:
    return Path(cfg["cache_root"]) / cfg["dataset_id"]
