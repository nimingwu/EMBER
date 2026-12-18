"""Encode complete audio events, then select NeuralBench word-centred windows."""

from __future__ import annotations
from pathlib import Path
import numpy as np
from eegbench.io import read_json, write_json
from eegbench.upstream import verify_runtime


def extract(cfg: dict, device: str = "cuda") -> dict:
    verify_runtime(Path(cfg["upstream_root"]))
    from neuralset.events.etypes import Audio
    from neuralset.extractors.audio import Wav2Vec
    from neuralset.extractors.meta import TimeAggregatedExtractor
    import soundfile

    root = Path(cfg["cache_root"]) / cfg["dataset_id"]
    metadata, targets = (read_json(root / "metadata.json"), read_json(root / "targets.json"))
    if (root / "embeddings.json").exists():
        raise FileExistsError("Target cache already exists")
    ids = sorted(targets)
    extractor = Wav2Vec(
        model_name="facebook/wav2vec2-large-xlsr-53",
        frequency=120,
        layers=[0.875, 0.917, 0.958, 1.0],
        layer_aggregation="mean",
        token_aggregation="mean",
        aggregation="first",
        device=device,
        dtype="float32",
        infra={"folder": str(root / "target_extractor_cache"), "cluster": None},
    )
    aggregate = TimeAggregatedExtractor(
        extractor=extractor, time_aggregation="mean", n_groups_concat=4
    )
    audio_events = {}
    values = []
    for target_id in ids:
        item = targets[target_id]
        audio_path = item["audio"]
        if audio_path not in audio_events:
            info = soundfile.info(audio_path)
            audio_events[audio_path] = Audio(
                filepath=audio_path,
                start=0,
                duration=info.duration,
                frequency=info.samplerate,
                timeline=f"segment-{item['segment']}",
            )
        value = aggregate(
            [audio_events[audio_path]], start=float(item["onset"]) - 0.5, duration=3.0
        )
        values.append(value.detach().cpu().numpy().reshape(-1))
    values = np.stack(values)
    if values.shape != (len(ids), 4096) or not np.isfinite(values).all():
        raise ValueError(f"Unexpected Wav2Vec target shape {values.shape}")
    np.save(root / "embeddings.npy", values.astype(np.float32), allow_pickle=False)
    write_json(
        root / "embeddings.json",
        {
            "target_ids": ids,
            "shape": list(values.shape),
            "dataset_cache_id": metadata["cache_id"],
            "extractor": extractor.model_dump(mode="json"),
            "model_commit": getattr(extractor.model.config, "_commit_hash", None),
            "time_aggregation": "mean",
            "n_groups_concat": 4,
            "context": "complete_audio_segment",
            "window": [-0.5, 2.5],
        },
    )
    return {"targets": len(ids), "shape": list(values.shape)}
