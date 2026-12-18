"""Dataset adapter: author 2-s EEG windows and NeuralBench study identities.

EEG indexing is copied from EEG2Video/EEG_preprocessing/
segment_raw_signals_200Hz.py (commit pinned in README). The released EEG
has already been downsampled to 200 Hz and filtered to 0.1-99 Hz.
"""

from __future__ import annotations
from collections import Counter
from pathlib import Path
import numpy as np


def _study(cfg: dict):
    import neuralfetch
    from neuralfetch.studies.liu2024eeg2video import Liu2024Eeg2video

    root = Path(cfg["dataset_root"])
    upstream = Path(cfg["upstream_root"]) / "neuroai" / "neuralfetch-repo"
    if not Path(neuralfetch.__file__).resolve().is_relative_to(upstream.resolve()):
        raise RuntimeError("NeuralFetch must be installed from the pinned local checkout")
    if root.name != "SEED-DV":
        raise ValueError(f"Expected the released SEED-DV folder: {root}")
    staging = Path(cfg["cache_root"]).parent / "neuralfetch_data"
    staging.mkdir(parents=True, exist_ok=True)
    study = Liu2024Eeg2video(path=staging)
    study.path.mkdir(parents=True, exist_ok=True)
    link = study.path / "SEED-DV"
    if not link.exists() and (not link.is_symlink()):
        link.symlink_to(root, target_is_directory=True)
    if link.resolve() != root.resolve():
        raise ValueError(f"NeuralFetch data link points to another dataset: {link}")
    return study


def inspect(cfg: dict) -> dict:
    root = Path(cfg["dataset_root"])
    eeg_files = sorted((root / "EEG").glob("sub*.npy"))
    labels = np.load(root / "Video" / "meta-info" / "All_video_label.npy", mmap_mode="r")
    if len(eeg_files) != 21 or labels.shape != (7, 40):
        raise ValueError(
            f"Expected 21 EEG files and (7,40) labels; got {len(eeg_files)}, {labels.shape}"
        )
    bad = []
    for path in eeg_files:
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        if value.shape != (7, 62, 104000) or value.dtype != np.float64:
            bad.append((path.name, value.shape, str(value.dtype)))
    if bad:
        raise ValueError(f"Unexpected released EEG arrays: {bad}")
    if len(np.unique(labels)) != 40:
        raise ValueError("Expected 40 video concept codes")
    if set(np.unique(labels).tolist()) != set(range(1, 41)):
        raise ValueError("Expected the authors' 1-40 concept codes")
    missing_videos = [
        name
        for name in (
            "1st_10min.mp4",
            "2nd_10min.mp4",
            "3rd_10min.mp4",
            "4th_10min.mp4",
            "5th_10min.mp4",
            "6th_10min.mp4",
            "7th_10min.mp4",
        )
        if not (root / "Video" / name).is_file()
    ]
    if missing_videos:
        raise FileNotFoundError(f"Missing videos: {missing_videos}")
    return {
        "eeg_files": len(eeg_files),
        "eeg_shape": [7, 62, 104000],
        "label_shape": list(labels.shape),
        "concepts": 40,
        "videos": 7,
    }


def prepare_clips(cfg: dict) -> dict:
    """Call NeuralFetch's clip writer, repairing its seven video-end overruns."""
    inspect(cfg)
    study = _study(cfg)
    save_dir = study.path / "prepare" / "video_clips"
    if not list(save_dir.glob("*.mp4")) and (not list(save_dir.glob("*events.csv"))):
        study.prepare_video_clips(study.path)
    _finish_neuralfetch_last_clips(study, save_dir)
    for block in range(1, 8):
        events = save_dir / f"block-{block:02d}_video_events.csv"
        if not events.is_file():
            raise FileNotFoundError(f"NeuralFetch did not create {events}")
    return {"video_clips": str(save_dir)}


def _finish_neuralfetch_last_clips(study, save_dir: Path) -> None:
    """Complete only the seven last clips that exceed the released video end."""
    import pandas as pd
    from moviepy import VideoFileClip

    block_names = ("1st", "2nd", "3rd", "4th", "5th", "6th", "7th")
    for block, ordinal in enumerate(block_names, start=1):
        events_path = save_dir / f"block-{block:02d}_video_events.csv"
        if events_path.is_file():
            continue
        names = [
            f"block-{block}_subblock-{j:02d}_clip-{k}.mp4"
            for j in range(1, 41)
            for k in range(1, 6)
        ]
        missing = [name for name in names if not (save_dir / name).is_file()]
        if missing != [names[-1]]:
            raise RuntimeError(
                f"Block {block}: expected only its final clip missing; got {missing}"
            )
        with VideoFileClip(study.path / "SEED-DV" / "Video" / f"{ordinal}_10min.mp4") as video:
            last_start = (72 + 39 * 312 + 1) / video.fps + 8
            overrun = last_start + 2 - video.duration
            if not 0 < overrun < 1 / video.fps:
                raise RuntimeError(f"Block {block}: unexpected final clip overrun {overrun}")
            corrected_start = video.duration - 2
            video.subclipped(corrected_start, video.duration).write_videofile(
                str(save_dir / names[-1])
            )
            rows = []
            for j in range(40):
                start = (72 + j * 312 + 1) / video.fps
                for k in range(5):
                    clip_start = corrected_start if (j, k) == (39, 4) else start + 2 * k
                    rows.append(
                        {
                            "type": "Video",
                            "start": clip_start,
                            "filepath": save_dir / names[j * 5 + k],
                        }
                    )
            pd.DataFrame(rows).to_csv(events_path, index=False)


def _video_table(study, cfg: dict):
    import pandas as pd

    blocks = []
    for block in range(7):
        frame = study._get_video_events({"block": block}).reset_index(drop=True)
        if len(frame) != 200:
            raise ValueError(f"Block {block}: expected 200 official video events")
        frame["type"] = "Video"
        frame["duration"] = study.CLIP_DURATION_S
        frame["timeline"] = f"block-{block + 1}"
        frame["block"] = block
        frame["target_id"] = frame.filepath.map(lambda path: Path(path).stem)
        for filename in frame.filepath:
            if not Path(filename).is_file():
                raise FileNotFoundError(filename)
        blocks.append(frame)
    events = pd.concat(blocks, ignore_index=True)
    from neuralset.events.transforms.splitting import SklearnSplit

    split = cfg["data"]
    events = SklearnSplit(
        split_by=split["split_by"],
        valid_split_ratio=split["valid_split_ratio"],
        test_split_ratio=split["test_split_ratio"],
        valid_random_state=split["valid_random_state"],
        test_random_state=split["test_random_state"],
    )._run(events)
    if events.target_id.nunique() != 1400 or events.split.isna().any():
        raise ValueError("Video IDs or NeuralBench split are incomplete")
    return events


def prepare(cfg: dict) -> dict:
    inspect(cfg)
    from eegbench.input_processing import recording_statistics
    from eegbench.preprocessing import CacheWriter
    from eegbench.upstream import verify_runtime

    verify_runtime(Path(cfg["upstream_root"]))
    study = _study(cfg)
    events = _video_table(study, cfg)
    root = Path(cfg["dataset_root"])
    cache = Path(cfg["cache_root"]) / cfg["dataset_id"]
    raw = study._load_raw({"subject": "sub1", "session": None, "block": 0})
    names = raw.ch_names
    positions = [item["loc"][:3].tolist() for item in raw.info["chs"]]
    if len(names) != 62 or not np.isfinite(positions).all():
        raise ValueError("Invalid upstream SEED-DV channel montage")
    del raw
    writer = CacheWriter(cache)
    normalizers = {}
    sources = []
    targets = {
        row.target_id: {
            "video": row.filepath,
            "duration": 2.0,
            "concept": row.concept,
            "category": row.category,
        }
        for row in events.itertuples(index=False)
    }
    for timeline in study.iter_timelines():
        subject = timeline["subject"]
        session = timeline["session"]
        eeg_name = f"{subject}_{session}.npy" if session else f"{subject}.npy"
        eeg_path = root / "EEG" / eeg_name
        eeg = np.load(eeg_path, mmap_mode="r", allow_pickle=False)
        block = timeline["block"]
        if eeg.shape != (7, 62, 104000):
            raise ValueError(f"Unexpected EEG shape: {eeg_path}: {eeg.shape}")
        recording_id = f"{subject}/{session or 'session1'}/block-{block + 1}"
        normalizers[recording_id] = recording_statistics(eeg[block], baseline_corrected=False)
        block_events = events.iloc[block * 200 : (block + 1) * 200]
        for class_id in range(40):
            for clip_id in range(5):
                start = (3 + 13 * class_id + 2 * clip_id) * 200
                segment = eeg[block, :, start : start + 400]
                event = block_events.iloc[class_id * 5 + clip_id]
                writer.add(
                    segment,
                    {
                        "sample_id": f"{recording_id}/clip-{class_id * 5 + clip_id + 1:03d}",
                        "subject": subject,
                        "recording_id": recording_id,
                        "target_id": event.target_id,
                        "group": event.concept,
                        "valid_length": 400,
                        "split": event.split,
                    },
                )
        if block == 0:
            sources.append({"path": str(eeg_path)})
        print(f"PREPARE_DONE {recording_id}: 200 EEG/video pairs", flush=True)
    writer.finish(
        {
            "dataset": cfg["dataset_id"],
            "modality": "video",
            "frequency": 200.0,
            "preprocessing": "EEG2Video_released_0.1-99Hz_200Hz_author_2s_indexing",
            "split_policy": "stimulus_disjoint",
            "input_protocol": "neuralbench_amplitude_v1",
            "eeg_unit": "V",
            "recording_normalizers": normalizers,
            "channel_names": names,
            "channel_positions": positions,
            "valid_channels": 62,
            "position_unit": "m",
            "coordinate_frame": "head",
            "author_code_commit": cfg["author_code_commit"],
        },
        targets,
        {
            "split_by": "concept",
            "split_source": "NeuralBench eeg/video/config.yaml",
            "video_event_source": "NeuralFetch Liu2024Eeg2video._get_video_events",
            "eeg_window_source": "EEG2Video EEG_preprocessing/segment_raw_signals_200Hz.py",
            "clip_timing_note": "NeuralFetch uses frame indices at actual 23.976 fps; video/EEG offset grows across each block, and the seven final clips are moved back 0.032 s to fit the file",
            "concept_split_counts": dict(Counter(events.groupby("concept").split.first())),
        },
    )
    return {"cache": str(cache), "samples": len(writer.rows), "targets": len(targets)}
