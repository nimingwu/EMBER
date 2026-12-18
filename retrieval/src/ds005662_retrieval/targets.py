"""Shared NeuralBench video target recipe for the CLI and GPU queue."""

from __future__ import annotations
from pathlib import Path
import numpy as np
from eegbench.io import read_json, write_json
from eegbench.upstream import verify_runtime


def make_video_extractor(cache: Path, device: str):
    from neuralset.extractors.video import HuggingFaceVideo

    return HuggingFaceVideo(
        model_name="facebook/vjepa2-vitg-fpc64-256",
        frequency=4,
        num_frames=64,
        clip_duration=None,
        aggregation="trigger",
        device=device,
        dtype="float32",
        infra={"folder": str(cache), "cluster": None},
    )


def mean_video_embedding(value) -> np.ndarray:
    """NeuralSet returns a TimedArray whose last axis is time."""
    if value.data is None:
        raise ValueError("Video extractor returned an empty TimedArray")
    array = np.asarray(value.data)
    if array.ndim != 2 or array.shape[0] != 1408 or array.shape[1] == 0:
        raise ValueError(f"Unexpected timed video embedding shape: {array.shape}")
    result = array.mean(axis=-1).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Video target contains nonfinite values")
    return result


def extract(cfg: dict, device="cuda"):
    verify_runtime(Path(cfg["upstream_root"]))
    from neuralset.events.etypes import Video

    root = Path(cfg["cache_root"]) / cfg["dataset_id"]
    metadata = read_json(root / "metadata.json")
    targets = read_json(root / "targets.json")
    ids = sorted(targets)
    if (root / "embeddings.json").exists():
        raise FileExistsError("Target cache already exists")
    events = [
        Video(
            filepath=targets[uid]["video"],
            start=0,
            duration=targets[uid]["duration"],
            timeline=str(uid),
        )
        for uid in ids
    ]
    extractor = make_video_extractor(root / "target_extractor_cache", device)
    values = np.stack([mean_video_embedding(x) for x in extractor._get_data(events)])
    if values.shape != (len(ids), 1408):
        raise ValueError(f"Unexpected V-JEPA2 embedding shape: {values.shape}")
    np.save(root / "embeddings.npy", values, allow_pickle=False)
    write_json(
        root / "embeddings.json",
        {
            "target_ids": ids,
            "shape": list(values.shape),
            "dataset_cache_id": metadata["cache_id"],
            "extractor": extractor.model_dump(mode="json"),
            "model_commit": getattr(extractor.model.config, "_commit_hash", None),
        },
    )
    return {"targets": len(ids), "shape": list(values.shape)}
