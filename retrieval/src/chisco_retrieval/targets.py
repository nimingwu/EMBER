from __future__ import annotations
from pathlib import Path
import numpy as np
from eegbench.io import read_json, write_json
from eegbench.upstream import verify_runtime


def extract(cfg, device="cuda", batch_size=16):
    verify_runtime(Path(cfg["upstream_root"]))
    from neuralset.events.etypes import Sentence
    from neuralset.extractors.text import HuggingFaceText

    root = Path(cfg["cache_root"]) / cfg["dataset_id"]
    meta = read_json(root / "metadata.json")
    targets = read_json(root / "targets.json")
    ids = sorted(targets)
    if (root / "embeddings.json").exists():
        raise FileExistsError("Target cache already exists")
    ext = HuggingFaceText(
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
    values = np.stack(
        [
            np.asarray(x).reshape(-1)
            for x in ext._get_data(
                [
                    Sentence(
                        text=targets[i]["text"], language="zh", start=0, duration=1, timeline=str(i)
                    )
                    for i in ids
                ]
            )
        ]
    )
    if values.shape != (len(ids), 768) or not np.isfinite(values).all():
        raise ValueError(f"Unexpected Chinese BERT shape {values.shape}")
    np.save(root / "embeddings.npy", values.astype("float32"), allow_pickle=False)
    write_json(
        root / "embeddings.json",
        {
            "target_ids": ids,
            "shape": list(values.shape),
            "dataset_cache_id": meta["cache_id"],
            "extractor": ext.model_dump(mode="json"),
            "model_commit": getattr(ext.model.config, "_commit_hash", None),
        },
    )
    return {"targets": len(ids), "shape": list(values.shape)}
