"""Resolve machine paths and enumerate independent experiments without importing torch."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml

from .roots import expand as _expand

CLASSIC_MODELS = (
    "shallow_fbcsp_net",
    "deep4net",
    "eegnet",
    "bdtcn",
    "atcnet",
    "eegconformer",
    "simpleconv_time_agg",
    "ctnet",

    "atm_s",
    "enigma",
    "glim",
    "eegvid",
)
FOUNDATION_MODELS = ("labram", "reve", "luna")
DATASETS = ("things_eeg", "zuco1", "zuco2")
UPSTREAM_COMMITS = {
    "neuroai": "096c01a13f32efb3da9de6a015fa40dd01c4e450",
    "ATM": "49cb3a20a0c1fd35fd2955f78d0e4d0f2939c70d",
    "GLIM": "e1f202cb793cfe7292fbc0072a4c26a7dd0660d9",
}


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if cfg.get("schema_version") != 1:
        raise ValueError("Expected schema_version: 1")
    if not cfg.get("models") or len(set(cfg["models"])) != len(cfg["models"]):
        raise ValueError("models must be nonempty and unique")
    if set(cfg["models"]) - set(CLASSIC_MODELS + FOUNDATION_MODELS):
        raise ValueError("Unsupported model name")
    if not cfg.get("datasets") or set(cfg["datasets"]) - set(DATASETS):
        raise ValueError(f"Choose dataset configs from {DATASETS}")
    if not cfg.get("seeds") or len(set(cfg["seeds"])) != len(cfg["seeds"]):
        raise ValueError("seeds must be nonempty and unique")
    if cfg["training"]["foundation_input"] != "source_then_resample":
        raise ValueError("Unsupported foundation_input protocol")
    for key in ("cache_root", "output_root", "upstream_root"):
        cfg[key] = str((path.parent / _expand(cfg[key])).resolve())
    for ds in cfg["datasets"].values():
        for key in ("root", "raw_root", "channel_file", "stimulus_csv", "image_root"):
            if key in ds:
                ds[key] = str((path.parent / _expand(ds[key])).resolve())
    return cfg


def experiments(cfg: dict, dataset: str | None = None, model: str | None = None):
    if dataset is not None and dataset not in cfg["datasets"]:
        raise ValueError(f"Unknown dataset: {dataset}")
    if model is not None and model not in cfg["models"]:
        raise ValueError(f"Model not selected: {model}")
    for ds in [dataset] if dataset else cfg["datasets"]:
        for name in [model] if model else cfg["models"]:
            for seed in cfg["seeds"]:
                yield {
                    "dataset": ds,
                    "model": name,
                    "seed": seed,
                    "run_id": f"{ds}/{name}/seed-{seed}",
                }


def dataset_config(cfg: dict, name: str) -> dict:
    out = deepcopy(cfg["datasets"][name])
    out["name"] = name
    return out


def eeg_cache_path(cfg: dict, dataset: str, model: str | None = None) -> Path:
    name = dataset
    if (
        dataset == "things_eeg"
        and model in FOUNDATION_MODELS
        and cfg["datasets"][dataset].get("foundation_input") == "official_recording_atm_trials_v2"
    ):
        name = f"things_eeg_{model}"
    return Path(cfg["cache_root"]) / name
