"""NeuralBench eeg/video V-JEPA2 target, using NeuralSet's extractor."""

from __future__ import annotations
from pathlib import Path
import numpy as np
from eegbench.io import read_json, write_json
from eegbench.upstream import verify_runtime


def extract_partition(cfg: dict, index: int, workers: int, device: str = "cuda") -> dict:
    if not 0 <= index < workers:
        raise ValueError("Worker index must be within the worker count")
    verify_runtime(Path(cfg["upstream_root"]))
    from neuralset.events.etypes import Video
    from neuralset.extractors.video import HuggingFaceVideo

    root = Path(cfg["cache_root"]) / cfg["dataset_id"]
    metadata = read_json(root / "metadata.json")
    targets = read_json(root / "targets.json")
    ids = sorted(targets)
    if (root / "embeddings.json").exists():
        raise FileExistsError("Target embeddings already exist")
    selected = list(range(index, len(ids), workers))
    part_dir = root / "target_parts"
    part_dir.mkdir(exist_ok=True)
    extractor_cache = root / "target_extractor_cache"
    extractor_cache.mkdir(exist_ok=True)
    part_path = part_dir / f"part-{index}.npz"
    info_path = part_dir / f"part-{index}.json"
    if part_path.exists() or info_path.exists():
        raise FileExistsError(f"Existing target partition {index}")
    extractor = HuggingFaceVideo(
        model_name=cfg["data"]["video_model"],
        frequency=cfg["data"]["video_frequency"],
        aggregation="trigger",
        num_frames=64,
        device=device,
        dtype="float32",
        infra={"folder": str(extractor_cache / f"worker-{index}"), "cluster": None},
    )
    events = [
        Video(filepath=targets[ids[i]]["video"], start=0, duration=2.0, timeline=ids[i])
        for i in selected
    ]
    values = []
    for timed in extractor._get_data(events):
        data = np.asarray(timed.data)
        if data.ndim != 2 or data.shape[0] != 1408 or data.shape[1] == 0:
            raise ValueError(f"Unexpected V-JEPA2 output: {data.shape}")
        values.append(data.mean(axis=-1).astype(np.float32))
    embeddings = np.stack(values)
    if embeddings.shape != (len(selected), 1408) or not np.isfinite(embeddings).all():
        raise ValueError(f"Unexpected target partition: {embeddings.shape}")
    np.savez(part_path, indices=np.asarray(selected, dtype=np.int32), values=embeddings)
    write_json(
        info_path,
        {
            "index": index,
            "workers": workers,
            "dataset_cache_id": metadata["cache_id"],
            "extractor": extractor.model_dump(mode="json"),
            "model_commit": getattr(extractor.model.config, "_commit_hash", None),
        },
    )
    return {"partition": index, "targets": len(selected), "path": str(part_path)}


def merge_partitions(cfg: dict, workers: int) -> dict:
    root = Path(cfg["cache_root"]) / cfg["dataset_id"]
    metadata = read_json(root / "metadata.json")
    ids = sorted(read_json(root / "targets.json"))
    if (root / "embeddings.json").exists():
        raise FileExistsError("Target embeddings already exist")
    embeddings = np.empty((len(ids), 1408), dtype=np.float32)
    seen = np.zeros(len(ids), dtype=bool)
    parts = []
    for index in range(workers):
        part_path = root / "target_parts" / f"part-{index}.npz"
        info = read_json(root / "target_parts" / f"part-{index}.json")
        if (info["index"], info["workers"], info["dataset_cache_id"]) != (
            index,
            workers,
            metadata["cache_id"],
        ):
            raise ValueError(f"Target partition {index} has a different identity")
        with np.load(part_path, allow_pickle=False) as part:
            indices = part["indices"]
            values = part["values"]
        expected = np.arange(index, len(ids), workers)
        if not np.array_equal(indices, expected) or values.shape != (len(expected), 1408):
            raise ValueError(f"Target partition {index} has wrong indices or shape")
        if not np.isfinite(values).all() or seen[indices].any():
            raise ValueError(f"Target partition {index} has invalid or duplicate values")
        embeddings[indices] = values
        seen[indices] = True
        parts.append(info)
    if not seen.all():
        raise ValueError("Missing video target indices")
    np.save(root / "embeddings.npy", embeddings, allow_pickle=False)
    write_json(
        root / "embeddings.json",
        {
            "target_ids": ids,
            "shape": list(embeddings.shape),
            "dataset_cache_id": metadata["cache_id"],
            "extractor": parts[0]["extractor"],
            "partitions": parts,
            "model_commit": parts[0]["model_commit"],
        },
    )
    return {"targets": len(ids), "shape": list(embeddings.shape)}


def extract(cfg: dict, device: str = "cuda") -> dict:
    extract_partition(cfg, 0, 1, device)
    return merge_partitions(cfg, 1)
