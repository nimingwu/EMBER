"""Frozen V-JEPA2 targets for the same one-minute windows as the EEG cache."""

from __future__ import annotations
import os
from pathlib import Path
import numpy as np
from eegbench.io import read_json, write_json
from eegbench.upstream import verify_runtime

MODEL_NAME = "facebook/vjepa2-vitg-fpc64-256"
MODEL_FRAMES = 64
TARGET_DIM = 1408


def make_extractor(cache: Path, device: str, window_seconds: float):
    from neuralset.extractors.video import HuggingFaceVideo

    class FloatFeaturesVideo(HuggingFaceVideo):
        """Keep model inference in bf16 while exporting NumPy-compatible features."""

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

    return FloatFeaturesVideo(
        model_name=MODEL_NAME,
        frequency=1.0 / window_seconds,
        num_frames=MODEL_FRAMES,
        clip_duration=window_seconds,
        aggregation="trigger",
        device=device,
        dtype="bfloat16" if device == "cuda" else "float32",
        infra={"folder": str(cache), "cluster": None},
    )


def _part_expected(uid: str, items: list[tuple[str, dict]], window_seconds: float):
    for index, (_, target) in enumerate(items):
        if target["video_id"] != uid or target["window_index"] != index:
            raise ValueError(f"Window IDs are not consecutive for {uid}")
    return {
        "target_ids": [target_id for target_id, _ in items],
        "window_seconds": window_seconds,
        "model_name": MODEL_NAME,
        "num_frames": MODEL_FRAMES,
    }


def extract(cfg: dict, device: str = "cuda") -> dict:
    verify_runtime(Path(cfg["upstream_root"]))
    from moviepy import VideoFileClip
    from neuralset.events.etypes import Video

    cache = Path(cfg["cache_root"]) / cfg["dataset_id"]
    metadata = read_json(cache / "metadata.json")
    targets = read_json(cache / "targets.json")
    if (cache / "embeddings.json").exists():
        raise FileExistsError("Embedding cache already completed")
    if (cache / "embeddings.npy").exists():
        raise FileExistsError("Embedding array exists without completion metadata")
    window_seconds = float(metadata["window_seconds"])
    trim_seconds = float(metadata["trim_seconds"])
    grouped: dict[str, list[tuple[str, dict]]] = {}
    for target_id, target in sorted(targets.items()):
        grouped.setdefault(target["video_id"], []).append((target_id, target))
    part_dir = cache / "target-parts"
    part_dir.mkdir(exist_ok=True)
    extractor = None
    all_values = {}
    first_settings = None
    first_commit = None
    for uid, items in sorted(grouped.items()):
        expected = _part_expected(uid, items, window_seconds)
        part_path = part_dir / f"{uid}.npz"
        info_path = part_dir / f"{uid}.json"
        if info_path.exists():
            info = read_json(info_path)
            if any((info.get(key) != value for key, value in expected.items())):
                raise ValueError(f"Saved video part uses different targets or extractor: {uid}")
            with np.load(part_path, allow_pickle=False) as part:
                values = np.asarray(part["values"], dtype=np.float32)
            print(f"REUSE_TARGET_PART {uid} windows={len(items)}", flush=True)
        else:
            if extractor is None:
                extractor = make_extractor(cache / "target-extractor-cache", device, window_seconds)
            with VideoFileClip(items[0][1]["video"]) as clip:
                fps = float(clip.fps)
            event = Video(
                filepath=items[0][1]["video"],
                start=0,
                offset=trim_seconds,
                duration=len(items) * window_seconds,
                frequency=fps,
                timeline=uid,
            )
            timed = next(iter(extractor._get_data([event])))
            values = np.asarray(timed.data, dtype=np.float32)
            if values.shape != (TARGET_DIM, len(items)):
                raise ValueError(f"Unexpected V-JEPA2 timed shape for {uid}: {values.shape}")
            values = values.T.copy()
            np.savez(part_path, values=values)
            info = {
                **expected,
                "extractor": extractor.model_dump(mode="json"),
                "model_commit": getattr(extractor.model.config, "_commit_hash", None),
            }
            write_json(info_path, info)
            print(f"EXTRACTED_TARGET_PART {uid} windows={len(items)}", flush=True)
        if values.shape != (len(items), TARGET_DIM) or not np.isfinite(values).all():
            raise ValueError(f"Invalid V-JEPA2 target part: {uid}")
        if first_settings is None:
            first_settings, first_commit = (info["extractor"], info["model_commit"])
        elif info["extractor"] != first_settings or info["model_commit"] != first_commit:
            raise ValueError("Video target shards use different model settings or revisions")
        all_values.update(zip(expected["target_ids"], values, strict=True))
    ids = sorted(targets)
    if set(all_values) != set(ids):
        raise ValueError("Video targets and extracted embeddings do not match")
    values = np.stack([all_values[uid] for uid in ids]).astype(np.float32)
    temp_path = cache / "embeddings.tmp.npy"
    np.save(temp_path, values, allow_pickle=False)
    final_path = cache / "embeddings.npy"
    os.replace(temp_path, final_path)
    write_json(
        cache / "embeddings.json",
        {
            "target_ids": ids,
            "shape": list(values.shape),
            "dataset_cache_id": metadata["cache_id"],
            "extractor": first_settings,
            "model_commit": first_commit,
            "parts": len(grouped),
        },
    )
    return {"targets": len(ids), "shape": list(values.shape), "parts": len(grouped)}
