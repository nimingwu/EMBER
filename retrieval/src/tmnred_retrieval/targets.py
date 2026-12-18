"""Reuse NeuralSet's text extractor for the released Chinese sentences."""

from pathlib import Path
import numpy as np
from eegbench.io import read_json, write_json
from eegbench.upstream import verify_runtime


def extract(cfg: dict, device: str = "cuda", batch_size: int = 8) -> dict:
    verify_runtime(Path(cfg["upstream_root"]))
    from neuralset.events.etypes import Sentence
    from neuralset.extractors.text import HuggingFaceText

    root = Path(cfg["cache_root"]) / cfg["dataset_id"]
    metadata = read_json(root / "metadata.json")
    if (root / "embeddings.json").exists():
        raise FileExistsError("Embedding cache already exists; use a new cache root to change it")
    targets = read_json(root / "targets.json")
    ids = sorted(targets)
    extractor = HuggingFaceText(
        model_name="bert-base-chinese",
        event_types="Sentence",
        contextualized=False,
        layers=0.6667,
        token_aggregation="mean",
        aggregation="trigger",
        device=device,
        batch_size=batch_size,
        dtype="float32",
        infra={"folder": str(root / "target_extractor_cache"), "cluster": None},
    )
    events = [
        Sentence(text=targets[uid]["text"], language="zh", start=0, duration=1, timeline=uid)
        for uid in ids
    ]
    values = np.stack([np.asarray(value).reshape(-1) for value in extractor._get_data(events)])
    if values.shape != (len(ids), 768) or not np.isfinite(values).all():
        raise ValueError(f"Unexpected Chinese BERT embeddings: {values.shape}")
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
    return {"targets": len(ids), "shape": list(values.shape)}
