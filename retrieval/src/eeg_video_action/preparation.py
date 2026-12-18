"""EEG preprocessing followed by fixed aligned retrieval windows.

The released .set files are already synchronized and split per video. We retain
the paper's signal operations but leave amplitude scaling to NeuralBench's
model-specific input adapter instead of applying the authors' CCA normalization.
"""

from __future__ import annotations
from functools import lru_cache
import importlib.util
from pathlib import Path
import numpy as np
from eegbench.input_processing import recording_statistics
from eegbench.preprocessing import CacheWriter, channel_metadata
from eegbench.splits import split_groups
from .planning import ACQUISITION_NAMES, EOG_NAMES, bad_channels, count_windows, discover, target_id

AUTHOR_UTILS = Path(__file__).resolve().parent / "_author_utils.py"


@lru_cache(maxsize=1)
def _author_preprocessing():
    """Load the pinned author's function directly from its source snapshot."""
    spec = importlib.util.spec_from_file_location("eeg_video_action_author_utils", AUTHOR_UTILS)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load author preprocessing: {AUTHOR_UTILS}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.preprocessing


def _read_header(path: Path) -> tuple[float, int]:
    import mne

    raw = mne.io.read_raw_eeglab(path, preload=False, verbose=False)
    if raw.ch_names != ACQUISITION_NAMES + EOG_NAMES:
        raise ValueError(f"Unexpected A/B/EXG acquisition order: {path}")
    frequency, n_times = (float(raw.info["sfreq"]), int(raw.n_times))
    if frequency != 2048:
        raise ValueError(f"Expected paper's 2048 Hz acquisition: {path}: {frequency}")
    raw.close()
    return (frequency, n_times)


def _video_duration(path: Path) -> float:
    from moviepy import VideoFileClip

    with VideoFileClip(str(path)) as clip:
        return float(clip.duration)


def _preprocess(path: Path, raw_bads: list[str], output_frequency: float):
    import mne

    raw, frequency, highfreq = _author_preprocessing()(
        str(path),
        HP_cutoff=0.5,
        AC_freqs=50,
        band=None,
        resamp_freqs=output_frequency,
        bads=list(raw_bads),
        eog=True,
        regression=True,
        normalize=False,
    )
    if frequency != output_frequency or highfreq is not None:
        raise ValueError(f"Unexpected author preprocessing output: {path}")
    montage = mne.channels.make_standard_montage("biosemi64")
    eeg_names = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]
    if eeg_names != montage.ch_names:
        raise ValueError(f"Processed EEG channel order differs from BioSemi64: {path}")
    eeg = raw.get_data(picks="eeg")
    if eeg.shape[0] != 64 or not np.isfinite(eeg).all():
        raise ValueError(f"Invalid processed EEG: {path}")
    raw.close()
    return (eeg, eeg_names)


def prepare(cfg: dict) -> dict:
    root = Path(cfg["dataset_root"])
    params = cfg["data"]
    subjects, videos = discover(root, params["expected_subjects"], params["expected_video_ids"])
    output_frequency = float(params["preprocessing_frequency"])
    window_seconds = float(params["window_seconds"])
    trim_seconds = float(params["trim_seconds"])
    window_samples = round(window_seconds * output_frequency)
    trim_samples = round(trim_seconds * output_frequency)
    assignments = split_groups(
        videos, params["test_fraction"], params["validation_fraction"], params["split_seed"]
    )
    plans = {}
    for uid, video in sorted(videos.items()):
        video_seconds = _video_duration(video)
        eeg_seconds = []
        for subject in subjects:
            frequency, n_times = _read_header(subject / f"{uid}_eeg.set")
            eeg_seconds.append(n_times / frequency)
        windows = count_windows([video_seconds, *eeg_seconds], trim_seconds, window_seconds)
        plans[uid] = {
            "video": video,
            "video_seconds": video_seconds,
            "min_eeg_seconds": min(eeg_seconds),
            "windows": windows,
        }
        print(f"PLAN video={uid} windows={windows} split={assignments[uid]}", flush=True)
    cache = Path(cfg["cache_root"]) / cfg["dataset_id"]
    writer = CacheWriter(cache)
    target_manifest = {}
    source_files = []
    for uid, plan in plans.items():
        video = plan["video"]
        source_files.append({"path": str(video)})
        for index in range(plan["windows"]):
            target_manifest[target_id(uid, index)] = {
                "video": str(video),
                "video_id": uid,
                "window_index": index,
                "offset": trim_seconds + index * window_seconds,
                "duration": window_seconds,
            }
    normalizers = {}
    info = None
    for subject_index, subject in enumerate(subjects, start=1):
        note = (subject / "README.txt").read_text(encoding="utf-8")
        bads = bad_channels(note)
        source_files.append({"path": str(subject / "README.txt")})
        for uid, plan in plans.items():
            path = subject / f"{uid}_eeg.set"
            eeg, names = _preprocess(path, bads, output_frequency)
            recording_id = f"{subject.name}/{uid}"
            normalizers[recording_id] = recording_statistics(eeg, baseline_corrected=False)
            current_info = channel_metadata(names, "biosemi64")
            if info is None:
                info = current_info
            elif current_info != info:
                raise ValueError(f"Channel metadata changed: {path}")
            for index in range(plan["windows"]):
                start = trim_samples + index * window_samples
                stop = start + window_samples
                if stop > eeg.shape[1] - trim_samples:
                    raise ValueError(f"Aligned window exceeds EEG after edge trimming: {path}")
                writer.add(
                    eeg[:, start:stop],
                    {
                        "sample_id": f"{recording_id}/window-{index:04d}",
                        "subject": subject.name,
                        "recording_id": recording_id,
                        "target_id": target_id(uid, index),
                        "group": uid,
                        "video_id": uid,
                        "window_index": index,
                        "start_seconds": trim_seconds + index * window_seconds,
                        "valid_length": window_samples,
                        "split": assignments[uid],
                    },
                )
            source_files.append({"path": str(path)})
            fdt = path.with_suffix(".fdt")
            source_files.append({"path": str(fdt), "bytes": fdt.stat().st_size})
            print(
                f"PREPARED {subject_index}/{len(subjects)} {recording_id} windows={plan['windows']}",
                flush=True,
            )
    if info is None:
        raise ValueError("No EEG recordings were processed")
    writer.finish(
        {
            "dataset": cfg["dataset_id"],
            "modality": "video",
            "frequency": output_frequency,
            "preprocessing": "yao2024_0p5hp_50notch_30hz_eogregression_1s_edges",
            "preprocessing_order": [
                "bad_channel_interpolation",
                "average_reference",
                "0.5_hz_highpass",
                "50_hz_notch",
                "30_hz_resample",
                "eog_regression",
                "one_second_edge_trim",
                "fixed_windows",
            ],
            "split_policy": "stimulus_disjoint",
            "input_protocol": "neuralbench_amplitude_v1",
            "eeg_unit": "V",
            "recording_normalizers": normalizers,
            "window_seconds": window_seconds,
            "trim_seconds": trim_seconds,
            **info,
        },
        target_manifest,
        {
            "source_code_commit": "4b5312a2cc0a6d7563618de305f4e20f08ba920a",
            "split_group": "whole_video_id",
            "target_unit": "aligned_nonoverlapping_video_window",
            "amplitude_adaptation": "NeuralBench model-specific scaling replaces author CCA block norm",
            "subjects": [s.name for s in subjects],
            "video_plans": {
                uid: {k: v for k, v in plan.items() if k != "video"} for uid, plan in plans.items()
            },
        },
    )
    return {
        "cache": str(cache),
        "subjects": len(subjects),
        "videos": len(videos),
        "targets": len(target_manifest),
        "samples": len(writer.rows),
    }
