"""NeuralBench DINOv2-Giant target extraction for the 2025 infant dataset."""

from __future__ import annotations
from pathlib import Path
import numpy as np
from eegbench.io import read_json, write_json
from eegbench.upstream import verify_runtime
from .config import cache_root


def extract(cfg: dict, device: str = "cuda", batch_size: int = 8) -> dict:
    verify_runtime(Path(cfg["upstream_root"]))
    from neuralset.events.etypes import Image
    from neuralset.extractors.image import HuggingFaceImage

    root = cache_root(cfg)
    if (root / "embeddings.npy").exists() or (root / "embeddings.json").exists():
        raise FileExistsError(f"Target cache already exists: {root}")
    metadata, targets = (read_json(root / "metadata.json"), read_json(root / "targets.json"))
    target_ids = sorted(targets)
    extractor = HuggingFaceImage(
        model_name="facebook/dinov2-giant",
        layers=0.6667,
        token_aggregation="mean",
        imsize=518,
        aggregation="trigger",
        device=device,
        batch_size=batch_size,
        dtype="float32",
        infra={"folder": str(root / "target_extractor_cache"), "cluster": None},
    )
    events = [
        Image(filepath=targets[target_id]["image"], start=0, duration=1, timeline=target_id)
        for target_id in target_ids
    ]
    embeddings = np.stack([np.asarray(value).reshape(-1) for value in extractor._get_data(events)])
    if embeddings.shape != (len(target_ids), 1536) or not np.isfinite(embeddings).all():
        raise ValueError(f"Unexpected DINOv2-Giant target shape: {embeddings.shape}")
    np.save(root / "embeddings.npy", embeddings.astype(np.float32), allow_pickle=False)
    write_json(
        root / "embeddings.json",
        {
            "target_ids": target_ids,
            "shape": list(embeddings.shape),
            "dataset_cache_id": metadata["cache_id"],
            "extractor": extractor.model_dump(mode="json"),
            "model_commit": getattr(extractor.model.config, "_commit_hash", None),
        },
    )
    return {"targets": len(target_ids), "shape": list(embeddings.shape)}
