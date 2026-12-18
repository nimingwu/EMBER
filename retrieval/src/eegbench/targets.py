"""Use NeuralSet's exact target extractors, including layer/token aggregation."""

from __future__ import annotations
from pathlib import Path
import numpy as np
from .io import read_json, write_json
from .upstream import verify_runtime


def extract_targets(cfg: dict, dataset: str, device: str = "cuda", batch_size: int = 8):
    verify_runtime(Path(cfg["upstream_root"]))
    from neuralset.events.etypes import Image, Sentence
    from neuralset.extractors.image import HuggingFaceImage
    from neuralset.extractors.text import HuggingFaceText

    root = Path(cfg["cache_root"]) / dataset
    metadata = read_json(root / "metadata.json")
    if (root / "embeddings.json").exists():
        raise FileExistsError("Embedding cache already exists; use a new cache root to change it")
    targets = read_json(root / "targets.json")
    ids = sorted(targets)
    common = {
        "layers": 0.6667,
        "token_aggregation": "mean",
        "aggregation": "trigger",
        "device": device,
        "batch_size": batch_size,
        "dtype": "float32",
        "infra": {"folder": str(root / "target_extractor_cache"), "cluster": None},
    }
    if metadata["modality"] == "image":
        extractor = HuggingFaceImage(model_name="facebook/dinov2-giant", imsize=518, **common)
        events = [
            Image(filepath=targets[uid]["image"], start=0, duration=1, timeline=uid) for uid in ids
        ]
        expected_dim = 1536
    else:
        text_config = cfg.get("datasets", {}).get(dataset, {})
        extractor = HuggingFaceText(
            model_name=text_config.get("text_model_name", "openai-community/gpt2"),
            event_types="Sentence",
            contextualized=False,
            **common,
        )
        events = [
            Sentence(
                text=targets[uid]["text"],
                start=0,
                duration=1,
                timeline=uid,
                **{"language": targets[uid]["language"]} if "language" in targets[uid] else {},
            )
            for uid in ids
        ]
        expected_dim = 768
    values = np.stack([np.asarray(value).reshape(-1) for value in extractor._get_data(events)])
    if values.shape != (len(ids), expected_dim) or not np.isfinite(values).all():
        raise ValueError(f"Unexpected target embeddings: {values.shape}")
    np.save(root / "embeddings.npy", values.astype(np.float32), allow_pickle=False)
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
    return {
        "dataset": dataset,
        "targets": len(ids),
        "shape": list(values.shape),
        "model": getattr(extractor, "model_name", None),
    }
