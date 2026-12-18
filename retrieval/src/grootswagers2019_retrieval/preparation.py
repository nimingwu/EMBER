"""MNE translation of the authors' ``preprocessing_200objs.m``.

The original script filters continuous EEG at 0.1--100 Hz, resamples it to
250 Hz, removes a leading rogue trigger when necessary, and epochs -100..1000
ms without baseline subtraction.  BIDS v2 exposes the already reconciled
event table, so this adapter uses its sample-indexed rows instead of attempting
to recreate EEGLAB's legacy trigger/bin-list machinery.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from eegbench.input_processing import recording_statistics
from eegbench.preprocessing import CacheWriter, channel_metadata
from eegbench.splits import split_groups
from .config import cache_root


def _run_events(vhdr: Path) -> Path:
    return vhdr.with_name(vhdr.name.replace("_eeg.vhdr", "_events.tsv"))


def _condition(table: pd.DataFrame, source_rate: float) -> tuple[str, float]:
    """Infer RSVP speed from within-sequence BIDS sample intervals, never run IDs."""
    onsets = table["onset"].to_numpy(dtype=float)
    if (
        len(onsets) < 2
        or not np.isfinite(onsets).all()
        or (not np.equal(onsets, np.round(onsets)).all())
    ):
        raise ValueError("BIDS onsets must be finite integer sample indices")
    intervals = np.diff(onsets) / source_rate * 1000.0
    local = intervals[intervals <= 250.0]
    if not len(local):
        raise ValueError("Cannot infer RSVP period from BIDS event intervals")
    period = float(np.median(local))
    if np.isclose(period, 200.0, atol=2.0):
        return ("5hz", period)
    if np.isclose(period, 50.0, atol=2.0):
        return ("20hz", period)
    raise ValueError(f"Unsupported RSVP period {period:.3f} ms")


def _sample_indices(raw, original_samples: np.ndarray, original_rate: float) -> np.ndarray:
    """Map BIDS source samples to the author-required post-resample samples."""
    seconds = original_samples.astype(float) / original_rate
    indices = raw.time_as_index(seconds, use_rounding=True) + raw.first_samp
    expected = np.rint(seconds * raw.info["sfreq"]).astype(int) + raw.first_samp
    if not np.array_equal(indices, expected):
        raise ValueError("Resampled BIDS event timing is not representable at 250 Hz")
    return indices.astype(int)


def _target_path(root: Path, row) -> Path:
    path = root / "stimuli" / str(row.stimulusname)
    if not path.is_file():
        raise FileNotFoundError(f"Missing 2019 RSVP stimulus: {path}")
    return path


def inspect(cfg: dict) -> dict:
    """Check BIDS input structure before preparing EEG."""
    import mne

    root = Path(cfg["dataset_root"])
    recordings = sorted(root.glob("sub-*/eeg/*_eeg.vhdr"))
    if len(recordings) != 32:
        raise ValueError(f"Expected 32 BrainVision recordings, found {len(recordings)}")
    matched, subjects, channels = ([], set(), None)
    for vhdr in recordings:
        table = pd.read_csv(_run_events(vhdr), sep="\t")
        raw = mne.io.read_raw_brainvision(vhdr, preload=False, verbose=False).pick("eeg")
        condition, period = _condition(table, float(raw.info["sfreq"]))
        if condition != cfg["condition"]:
            continue
        current = channel_metadata(raw.ch_names, cfg["data"]["montage"])
        if channels is not None and current != channels:
            raise ValueError(f"{vhdr}: channel metadata differs across recordings")
        channels = current
        subjects.add(vhdr.parents[1].name)
        matched.append(
            {
                "recording": str(vhdr),
                "period_ms": period,
                "events": len(table),
                "non_targets": int(table["istarget"].astype(int).eq(0).sum()),
            }
        )
    if len(matched) != 16 or len(subjects) != 16:
        raise ValueError(
            f"Expected one {cfg['condition']} recording for every participant, found {len(matched)}"
        )
    return {
        "condition": cfg["condition"],
        "recordings": len(matched),
        "subjects": len(subjects),
        "channels": len(channels["channel_names"]),
        "recording_summary": matched,
    }


def prepare(cfg: dict) -> dict:
    import mne

    root, cache = (Path(cfg["dataset_root"]), cache_root(cfg))
    recordings = sorted(root.glob("sub-*/eeg/*_eeg.vhdr"))
    if len(recordings) != 32:
        raise ValueError(
            f"Expected 32 BrainVision recordings (16 participants x 2), found {len(recordings)}"
        )
    writer = CacheWriter(cache)
    targets: dict[str, dict] = {}
    source_files, normalizers, condition_files = ([], {}, [])
    info = None
    for vhdr in recordings:
        events_path = _run_events(vhdr)
        if not events_path.is_file():
            raise FileNotFoundError(events_path)
        table = pd.read_csv(events_path, sep="\t")
        required = {"onset", "stimulusname", "stimulusnumber", "istarget", "trialnumber"}
        if missing := (required - set(table.columns)):
            raise ValueError(f"{events_path}: missing {sorted(missing)}")
        raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose=False).pick("eeg")
        original_rate = float(raw.info["sfreq"])
        if not np.isclose(original_rate, 1000.0):
            raise ValueError(f"{vhdr}: expected 1000 Hz source EEG, found {original_rate}")
        observed_condition, observed_period = _condition(table, original_rate)
        if observed_condition != cfg["condition"]:
            continue
        if not np.isclose(observed_period, cfg["data"]["period_ms"], atol=2.0):
            raise ValueError(f"{vhdr}: {observed_period} ms conflicts with configured condition")
        subject, run = (vhdr.parents[1].name, vhdr.name.split("_run-")[1].split("_")[0])
        print(f"Preparing {subject} run-{run} ({observed_condition})", flush=True)
        raw.filter(
            *cfg["data"]["bandpass"], n_jobs=int(cfg["data"]["preprocessing_jobs"]), verbose=False
        )
        raw.resample(
            float(cfg["data"]["output_frequency"]),
            n_jobs=int(cfg["data"]["preprocessing_jobs"]),
            verbose=False,
        )
        selection = (
            table if cfg["data"]["include_targets"] else table[table["istarget"].astype(int).eq(0)]
        )
        selection = selection.reset_index(drop=True)
        samples = _sample_indices(raw, selection["onset"].to_numpy(dtype=int), original_rate)
        events = np.c_[samples, np.zeros(len(samples), dtype=int), np.ones(len(samples), dtype=int)]
        epochs = mne.Epochs(
            raw,
            events,
            tmin=float(cfg["data"]["epoch"][0]),
            tmax=float(cfg["data"]["epoch"][1]),
            baseline=None,
            detrend=None,
            proj=False,
            preload=True,
            verbose=False,
        )
        if len(epochs) != len(selection):
            raise ValueError(
                f"{vhdr}: epoch count {len(epochs)} differs from selected BIDS rows {len(selection)}"
            )
        current_info = channel_metadata(raw.ch_names, cfg["data"]["montage"])
        if info is not None and current_info != info:
            raise ValueError(f"{vhdr}: EEG channel names or positions differ across recordings")
        info = current_info
        recording_id = f"{subject}/run-{run}"
        normalizers[recording_id] = recording_statistics(raw.get_data(), baseline_corrected=False)
        source_files.extend([{"path": str(vhdr)}, {"path": str(events_path)}])
        condition_files.append({"recording_id": recording_id, "period_ms": observed_period})
        for ordinal, (eeg, row) in enumerate(
            zip(epochs.get_data(copy=True), selection.itertuples(index=False))
        ):
            image = _target_path(root, row)
            target_id = f"stim-{int(row.stimulusnumber):03d}"
            target = {
                "image": str(image),
                "stimulusnumber": int(row.stimulusnumber),
                "stimulusname": str(row.stimulusname),
                "concept": str(row.levelC),
            }
            existing = targets.setdefault(target_id, target)
            if existing != target:
                raise ValueError(f"{target_id}: inconsistent image metadata across trials")
            writer.add(
                eeg,
                {
                    "sample_id": f"{recording_id}/trial-{ordinal:04d}",
                    "subject": subject,
                    "run": run,
                    "recording_id": recording_id,
                    "target_id": target_id,
                    "valid_length": eeg.shape[-1],
                    "split": "unassigned",
                },
            )
    if not writer.rows:
        raise ValueError(f"No recordings matched {cfg['condition']}")
    if not cfg["data"]["include_targets"] and len(targets) != 200:
        raise ValueError(f"Expected the 200 non-target images, found {len(targets)}")
    assignments = split_groups(
        targets,
        cfg["data"]["test_fraction"],
        cfg["data"]["validation_fraction"],
        cfg["data"]["split_seed"],
    )
    for row in writer.rows:
        row["split"] = assignments[row["target_id"]]
    writer.finish(
        {
            "dataset": cfg["dataset_id"],
            "modality": "image",
            "frequency": float(cfg["data"]["output_frequency"]),
            "preprocessing": "author_preprocessing_200objs_continuous_0.1_100_then_250hz_epoch_-0.1_1.0_no_baseline",
            "preprocessing_order": [
                "continuous_bandpass_0.1_100",
                "continuous_resample_250",
                "epoch_-0.1_1.0_no_baseline",
            ],
            "author_source": "OSF a7knv/code/preprocessing_200objs.m",
            "split_policy": "stimulus_disjoint",
            "input_protocol": "neuralbench_amplitude_v1",
            "eeg_unit": "V",
            "recording_normalizers": normalizers,
            **info,
        },
        targets,
        {
            "condition": cfg["condition"],
            "condition_recordings": condition_files,
            "author_rogue_trigger_handling": "BIDS events.tsv already contains reconciled stimulus rows; no raw trigger is inferred",
            "target_policy": "200 RSVP non-target object images; target-detection filler trials excluded",
        },
    )
    return {
        "cache": str(cache),
        "condition": cfg["condition"],
        "samples": len(writer.rows),
        "targets": len(targets),
        "shape": writer.shape,
    }
