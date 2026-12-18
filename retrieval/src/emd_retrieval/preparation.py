"""Read released derivatives without changing EEG preprocessing.

The author's preprocess_eeg.py writes one H5 ``eeg`` array per subject/session
and one NumPy metadata dictionary per subject. This adapter only joins those
trials to the published MP4 IDs and crops the 3-second presentation interval.
"""

from __future__ import annotations
from collections import Counter
from pathlib import Path
import h5py
import numpy as np


def target_id(stimulus_id: int) -> str:
    if not 1 <= stimulus_id <= 1102:
        raise ValueError(f"EMD stimulus ID outside the published set: {stimulus_id}")
    return f"{stimulus_id:04d}"


def published_split(stimulus_id: int, validation: dict[int, str]) -> str:
    return "test" if stimulus_id > 1000 else validation[stimulus_id]


def cap_channel_metadata(names: list[str]) -> dict:
    """Read the matching EasyCap CACS-128 vendor positions by channel name."""
    import mne

    cap = Path(__file__).resolve().parent / "resources" / "CACS-128_NO_REF.bvef"
    montage = mne.channels.read_custom_montage(cap)
    missing = set(names) - set(montage.ch_names)
    if missing:
        raise ValueError(f"EMD channels absent from EasyCap CACS-128: {sorted(missing)}")
    info = mne.create_info(names, sfreq=500, ch_types="eeg")
    info.set_montage(montage)
    positions = [channel["loc"][:3].tolist() for channel in info["chs"]]
    if not np.isfinite(positions).all():
        raise ValueError("Nonfinite EasyCap electrode positions")
    return {
        "channel_names": names,
        "channel_positions": positions,
        "position_unit": "m",
        "coordinate_frame": "vendor_cap_unknown",
        "valid_channels": len(names),
        "montage": "EasyCap CACS-128_NO_REF",
    }


def inspect(cfg: dict) -> tuple[dict, list[dict]]:
    """Check all mounted author files and trial-to-stimulus alignment before writing."""
    root = Path(cfg["dataset_root"])
    params = cfg["data"]
    eeg_root = root / params["eeg_subdir"]
    video_root = root / params["video_subdir"]
    videos = {
        uid: video_root / ("train" if uid <= 1000 else "test") / f"{uid:04d}.mp4"
        for uid in range(1, 1103)
    }
    missing = [str(path) for path in videos.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} published MP4s, first: {missing[0]}")
    if (
        len(list((video_root / "train").glob("*.mp4"))) != 1000
        or len(list((video_root / "test").glob("*.mp4"))) != 102
    ):
        raise ValueError("Mounted EMD train/test video counts differ from the paper")
    catalog = []
    reference_names = None
    reference_times = None
    seen = set()
    counts = Counter()
    for subject in range(1, params["subjects"] + 1):
        sub = f"sub-{subject:02d}"
        folder = eeg_root / sub
        metadata_path = folder / f"{sub}_eeg_metadata.npy"
        metadata = np.load(metadata_path, allow_pickle=True).item()
        names = list(metadata["ch_names"])
        times = np.asarray(metadata["times"], dtype=np.float64)
        if len(names) != 127 or len(set(names)) != 127 or times.shape != (1800,):
            raise ValueError(f"Unexpected author EEG channels/time axis: {metadata_path}")
        if not np.allclose(np.diff(times), 1 / 500, atol=1e-07):
            raise ValueError(f"Expected 500 Hz author EEG time axis: {metadata_path}")
        if reference_names is None:
            reference_names, reference_times = (names, times)
        elif names != reference_names or not np.array_equal(times, reference_times):
            raise ValueError(f"Channel/time order differs between subjects: {metadata_path}")
        for session in range(1, params["sessions"] + 1):
            ses = f"ses-{session:02d}"
            ids = np.asarray(metadata["stimulus_id"][ses]).reshape(-1)
            runs = np.asarray(metadata["run_number"][ses]).reshape(-1)
            trials = np.asarray(metadata["trial_number"][ses]).reshape(-1)
            if not len(ids) == len(runs) == len(trials) or len(ids) == 0:
                raise ValueError(f"Metadata columns differ or are empty: {sub}/{ses}")
            if np.any(ids < 1) or np.any(ids > 1102):
                raise ValueError(f"Stimulus IDs outside 1..1102: {sub}/{ses}")
            h5_path = folder / f"{sub}_{ses}_preprocessed_eeg.h5"
            with h5py.File(h5_path, "r") as source:
                shape = source["eeg"].shape
                dtype = source["eeg"].dtype
            if shape != (len(ids), 127, 1800) or dtype != np.dtype("float32"):
                raise ValueError(f"H5/metadata mismatch: {h5_path}: {shape}, {dtype}")
            catalog.append(
                {
                    "subject": sub,
                    "session": ses,
                    "metadata_path": metadata_path,
                    "h5_path": h5_path,
                    "ids": ids,
                    "runs": runs,
                    "trials": trials,
                    "names": names,
                    "times": times,
                }
            )
            counts["trials"] += len(ids)
            counts["train_trials"] += int(np.count_nonzero(ids <= 1000))
            counts["test_trials"] += int(np.count_nonzero(ids > 1000))
            seen.update((int(uid) for uid in ids))
    if seen != set(videos):
        raise ValueError(
            f"EEG does not cover every published video; missing {sorted(set(videos) - seen)[:10]}"
        )
    summary = {
        "subjects": 6,
        "sessions": len(catalog),
        "videos": len(videos),
        "channels": len(reference_names),
        "released_samples_per_trial": len(reference_times),
        **dict(counts),
    }
    return (summary, catalog)


def prepare(cfg: dict) -> dict:
    from eegbench.input_processing import recording_statistics
    from eegbench.preprocessing import CacheWriter
    from eegbench.splits import split_groups

    summary, catalog = inspect(cfg)
    params = cfg["data"]
    validation = split_groups(
        range(1, 1001),
        test_fraction=0,
        validation_fraction=params["validation_fraction_of_train"],
        seed=params["split_seed"],
    )
    times = catalog[0]["times"]
    start = int(np.searchsorted(times, params["eeg_window_start"], side="left"))
    stop = int(
        np.searchsorted(
            times, params["eeg_window_start"] + params["eeg_window_duration"], side="left"
        )
    )
    if (start, stop) != (50, 1550) or stop - start != 1500:
        raise ValueError(f"Unexpected EMD [0,3) time crop: [{start},{stop})")
    video_root = Path(cfg["dataset_root"]) / params["video_subdir"]
    targets = {
        target_id(uid): {
            "video": str(video_root / ("train" if uid <= 1000 else "test") / f"{uid:04d}.mp4"),
            "video_id": uid,
            "duration": 3.0,
        }
        for uid in range(1, 1103)
    }
    cache = Path(cfg["cache_root"]) / cfg["dataset_id"]
    writer = CacheWriter(cache)
    positions = cap_channel_metadata(catalog[0]["names"])
    normalizers = {}
    source_files = []
    for entry in catalog:
        recording_id = f"{entry['subject']}/{entry['session']}"
        source_files.append({"path": str(entry["metadata_path"])})
        source_files.append(
            {"path": str(entry["h5_path"]), "bytes": entry["h5_path"].stat().st_size}
        )
        with h5py.File(entry["h5_path"], "r") as source:
            eeg = np.asarray(source["eeg"][:, :, start:stop], dtype=np.float32)
        if not np.isfinite(eeg).all():
            raise ValueError(f"Nonfinite author-preprocessed EEG: {entry['h5_path']}")
        session_signal = eeg.transpose(1, 0, 2).reshape(127, -1)
        normalizers[recording_id] = recording_statistics(session_signal, baseline_corrected=True)
        del session_signal
        for index, uid in enumerate(entry["ids"]):
            uid = int(uid)
            writer.add(
                eeg[index],
                {
                    "sample_id": f"{recording_id}/row-{index:04d}",
                    "subject": entry["subject"],
                    "recording_id": recording_id,
                    "target_id": target_id(uid),
                    "group": target_id(uid),
                    "video_id": uid,
                    "session": entry["session"],
                    "run_number": int(entry["runs"][index]),
                    "trial_number": int(entry["trials"][index]),
                    "valid_length": 1500,
                    "split": published_split(uid, validation),
                },
            )
        del eeg
        print(f"PREPARED {recording_id}: {len(entry['ids'])} trials", flush=True)
    writer.finish(
        {
            "dataset": "emd",
            "modality": "video",
            "frequency": 500,
            "preprocessing": "gifford2026_published_derivatives",
            "preprocessing_order": [
                "author_0.1_to_40_hz",
                "author_ica_blink_removal",
                "author_epoch_-0.1_to_3.5_s",
                "author_500_hz_autoreject",
                "author_prestimulus_baseline",
                "retrieval_crop_0_to_3_s",
            ],
            "split_policy": "stimulus_disjoint",
            "input_protocol": "neuralbench_amplitude_v1",
            "eeg_unit": "V",
            "recording_normalizers": normalizers,
            "window_seconds": 3.0,
            "author_code_commit": "90fae5485f015227f607769e12085cec80b25f08",
            "released_epoch_samples": 1800,
            "crop_indices": [start, stop],
            **positions,
        },
        targets,
        {
            "split_group": "published_video_id",
            "target_unit": "whole_3_second_video",
            "validation": "NeuralBench 20% of published training videos, seed 33",
            "published_test_ids": [1001, 1102],
            "release_inspection": summary,
        },
    )
    return {
        "cache": str(cache),
        "samples": len(writer.rows),
        "targets": len(targets),
        "release": summary,
    }
