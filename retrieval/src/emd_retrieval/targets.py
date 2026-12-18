"""NeuralBench's frozen V-JEPA2 video target on each published 3-second MP4."""

from __future__ import annotations
import os
from pathlib import Path
import numpy as np
import torch
from eegbench.io import read_json, write_json
from eegbench.upstream import verify_runtime


def make_extractor(cfg: dict, cache: Path, device: str):
    from neuralset.extractors.video import HuggingFaceVideo

    class FloatFeaturesVideo(HuggingFaceVideo):
        """Use the existing video extractor while exporting float32 NumPy values."""

        def _download_huggingface_snapshot(self):
            from huggingface_hub import snapshot_download
            from huggingface_hub.errors import LocalEntryNotFoundError

            options = {"repo_id": self.model_name, "ignore_patterns": ["original/*"]}
            try:
                snapshot_download(**options, local_files_only=True)
            except LocalEntryNotFoundError:
                snapshot_download(**options)

        def _aggregate_tokens(self, latents):
            return super()._aggregate_tokens(latents).float()

    params = cfg["data"]
    return FloatFeaturesVideo(
        model_name=params["video_feature_model"],
        frequency=params["video_feature_frequency"],
        num_frames=params["video_feature_frames"],
        aggregation="trigger",
        device=device,
        dtype="bfloat16" if device == "cuda" else "float32",
        infra={"folder": str(cache), "cluster": None},
    )


def extract(
    cfg: dict,
    device: str = "cuda",
    shard_index: int = 0,
    shard_count: int = 1,
    finalize: bool = False,
) -> dict:
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError("shard-index must be in [0, shard-count)")
    if finalize and (shard_count != 1 or shard_index != 0):
        raise ValueError("finalize reads every part; omit shard flags")
    verify_runtime(Path(cfg["upstream_root"]))
    from moviepy import VideoFileClip
    from neuralset.events.etypes import Video
    from neuralset.extractors.meta import TimeAggregatedExtractor

    cache = Path(cfg["cache_root"]) / cfg["dataset_id"]
    metadata = read_json(cache / "metadata.json")
    targets = read_json(cache / "targets.json")
    if (cache / "embeddings.json").exists():
        raise FileExistsError("EMD video embeddings already completed")
    if (cache / "embeddings.npy").exists():
        raise FileExistsError("Embedding array exists without completion metadata")
    if len(targets) != 1102:
        raise ValueError("Expected all 1,102 published videos")
    part_dir = cache / "target-parts"
    part_dir.mkdir(exist_ok=True)
    extractor = None
    aggregate = None
    values = {}
    settings = None
    model_commit = None
    for uid, target in sorted(targets.items()):
        if not finalize and int(uid) % shard_count != shard_index:
            continue
        path = Path(target["video"])
        expected = {
            "target_id": uid,
            "model_name": cfg["data"]["video_feature_model"],
            "frequency": cfg["data"]["video_feature_frequency"],
            "num_frames": cfg["data"]["video_feature_frames"],
            "duration": 3.0,
            "time_aggregation": "mean",
        }
        part_path = part_dir / f"{uid}.npy"
        info_path = part_dir / f"{uid}.json"
        if info_path.exists():
            info = read_json(info_path)
            if any((info.get(key) != value for key, value in expected.items())):
                raise ValueError(f"Saved target settings or video changed: {uid}")
            vector = np.load(part_path, allow_pickle=False)
        else:
            if finalize:
                raise FileNotFoundError(f"Video feature part missing: {uid}")
            if extractor is None:
                extractor = make_extractor(cfg, cache / "target-extractor-cache", device)
                aggregate = TimeAggregatedExtractor(extractor=extractor, time_aggregation="mean")
            with VideoFileClip(str(path)) as clip:
                fps = float(clip.fps)
                event_duration = min(3.0, float(clip.duration))
            event = Video(
                filepath=str(path),
                start=0,
                offset=0,
                duration=event_duration,
                frequency=fps,
                timeline=uid,
            )
            timed = next(iter(extractor._get_data([event])))
            vector = (
                aggregate._aggregate(torch.from_numpy(np.asarray(timed.data)))
                .numpy()
                .astype(np.float32)
            )
            if vector.shape != (cfg["data"]["video_feature_dim"],) or not np.isfinite(vector).all():
                raise ValueError(f"Invalid frozen video feature: {uid}, {vector.shape}")
            np.save(part_path, vector, allow_pickle=False)
            info = {
                **expected,
                "extractor": extractor.model_dump(mode="json"),
                "video_event_duration": event_duration,
                "model_commit": getattr(extractor.model.config, "_commit_hash", None),
            }
            write_json(info_path, info)
            print(f"EXTRACTED {uid}/1102", flush=True)
        if vector.shape != (cfg["data"]["video_feature_dim"],) or not np.isfinite(vector).all():
            raise ValueError(f"Invalid cached video feature: {uid}")
        if settings is None:
            settings, model_commit = (info["extractor"], info["model_commit"])
        elif settings != info["extractor"] or model_commit != info["model_commit"]:
            raise ValueError("Video features use different model settings or revisions")
        values[uid] = vector
    if shard_count > 1:
        return {
            "shard_index": shard_index,
            "shard_count": shard_count,
            "completed_targets": len(values),
        }
    ids = sorted(targets)
    matrix = np.stack([values[uid] for uid in ids]).astype(np.float32)
    temporary = cache / "embeddings.tmp.npy"
    np.save(temporary, matrix, allow_pickle=False)
    final = cache / "embeddings.npy"
    os.replace(temporary, final)
    write_json(
        cache / "embeddings.json",
        {
            "target_ids": ids,
            "shape": list(matrix.shape),
            "dataset_cache_id": metadata["cache_id"],
            "extractor": settings,
            "model_commit": model_commit,
            "parts": len(ids),
        },
    )
    return {"targets": len(ids), "shape": list(matrix.shape)}
