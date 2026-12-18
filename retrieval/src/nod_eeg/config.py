"""NOD-only configuration and protocol validation."""

from __future__ import annotations

from pathlib import Path

import yaml


CLASSIC_MODELS = (
    "shallow_fbcsp_net",
    "deep4net",
    "eegnet",
    "bdtcn",
    "atcnet",
    "eegconformer",
    "simpleconv_time_agg",
    "ctnet",
)
FOUNDATION_MODELS = ("labram", "reve", "luna")
LOCAL_MODELS = ("atm_s", "enigma", "glim", "eegvid")
ALL_MODELS = CLASSIC_MODELS + FOUNDATION_MODELS + LOCAL_MODELS


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if cfg.get("schema_version") != 1:
        raise ValueError("Expected schema_version: 1")
    if not cfg.get("models") or set(cfg["models"]) - set(ALL_MODELS):
        raise ValueError("models must be a nonempty subset of the supported benchmark models")
    if len(cfg["models"]) != len(set(cfg["models"])):
        raise ValueError("models must be unique")
    if not cfg.get("seeds") or len(cfg["seeds"]) != len(set(cfg["seeds"])):
        raise ValueError("seeds must be nonempty and unique")
    train = cfg["training"]
    if (train["epochs"], train["patience"]) != (50, 10):
        raise ValueError("NOD control protocol is fixed at 50 epochs with patience 10")
    if train["monitor"] != "val/batch_top5_acc":
        raise ValueError("NOD retrieval checkpoint selection must monitor val/batch_top5_acc")
    data = cfg["data"]
    if tuple(data["bandpass"]) != (0.1, 100.0):
        raise ValueError("NOD protocol is fixed to a 0.1--100 Hz public data band")
    if tuple(data["epoch"]) != (-0.1, 0.8) or tuple(data["baseline"]) != (-0.1, 0.0):
        raise ValueError("NOD epoch/baseline protocol must be -0.1--0.8 / -0.1--0 s")
    if data["split"]["group_column"] != "class_id":
        raise ValueError("NOD cognitive decoding split is fixed to leave-concept-out class_id")
    for key in ("dataset_root", "cache_root", "output_root", "upstream_root"):
        cfg[key] = str((path.parent / cfg[key]).resolve())
    cfg["config_path"] = str(path)
    return cfg


def cache_root(cfg: dict, model: str | None = None) -> Path:



    return Path(cfg["cache_root"]) / "nod_eeg"


def run_directory(cfg: dict, model: str, seed: int) -> Path:
    return Path(cfg["output_root"]) / "nod_eeg" / model / f"seed-{seed}"
