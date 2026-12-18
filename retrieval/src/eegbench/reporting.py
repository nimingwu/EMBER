import json

"""Verify artifacts and report dataset-local scores without pooling datasets."""
from pathlib import Path
import numpy as np
import pandas as pd
from .config import experiments
from .io import read_json, read_rows
from .splits import validate_splits

METRIC = "test/full_retrieval/top5_acc_subject-agg"


def check_cache(cfg: dict, dataset: str):
    root = Path(cfg["cache_root"]) / dataset
    metadata = read_json(root / "metadata.json")
    rows = read_rows(root / "samples.jsonl")
    stats = validate_splits(rows, metadata.get("split_policy", "stimulus_disjoint"))
    row_counts = {}
    for shard in metadata["shards"]:
        path = root / shard["file"]
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        if (
            list(data.shape) != [shard["samples"], *metadata["shape"]]
            or not np.isfinite(data).all()
        ):
            raise ValueError(f"Invalid EEG array: {path}")
        row_counts[shard["file"]] = len(data)
    for row in rows:
        if not 0 <= row["row"] < row_counts[row["shard"]]:
            raise ValueError("Shard index outside array")
        if not 0 < row["valid_length"] <= metadata["shape"][-1]:
            raise ValueError("Invalid time mask length")
    return {"dataset": dataset, "cache_id": metadata["cache_id"], "splits": stats}


def summarize(cfg: dict):
    root = Path(cfg["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    scores, missing = ([], [])
    protocols = set()
    for item in experiments(cfg):
        directory = root / item["run_id"]
        if (
            not (directory / "status.json").exists()
            or read_json(directory / "status.json")["status"] != "complete"
        ):
            missing.append(item)
            continue
        result = read_json(directory / "metrics.json")
        snapshot = read_json(directory / "experiment.json")
        protocols.add(json.dumps(snapshot["config"]["training"], sort_keys=True))
        for key in ("dataset", "model", "seed"):
            if result[key] != item[key]:
                raise ValueError(f"Result identity mismatch: {directory}")
        scores.append(result)
    if len(protocols) > 1:
        raise ValueError("Refusing to combine different training settings")
    if not scores:
        print("No completed experiments")
        return
    table = pd.DataFrame(scores)
    if (table.groupby("dataset").cache_id.nunique() > 1).any():
        raise ValueError("Refusing to combine different cache versions within a dataset")
    table.to_csv(root / "per_seed.csv", index=False)
    summary = table.groupby(["dataset", "model"])[METRIC].agg(["count", "mean", "std", "sem"])
    summary["expected_seeds"] = len(cfg["seeds"])
    summary["complete"] = summary["count"] == len(cfg["seeds"])
    summary.to_csv(root / "per_dataset_model.csv")
