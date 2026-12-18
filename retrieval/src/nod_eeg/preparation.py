"""Prepare NOD's released clean continuous EEG into a single public cache.

The released epoch files are deliberately not read: their metadata says
0.1--40 Hz.  We use only the released continuous clean files and validate their
0.1--100 Hz provenance before epoching.
"""

from __future__ import annotations
from uuid import uuid4
import re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from .config import cache_root
from .io import write_json, write_rows

RUN_RE = re.compile(
    "sub-(?P<subject>[^_]+)_ses-(?P<session>[^_]+)_task-ImageNet_run-(?P<run>[^_]+)_eeg_clean\\.fif$"
)


def entity(value) -> str:
    """Make `01`, `sub-01`, and integer 1 compare as the same BIDS entity."""
    match = re.search("(\\d+)", str(value))
    if not match:
        raise ValueError(f"Cannot normalize BIDS entity: {value!r}")
    return str(int(match.group(1)))


def run_identity(path: Path) -> tuple[str, str, str]:
    match = RUN_RE.search(path.name)
    if not match:
        raise ValueError(f"Unexpected NOD clean FIF name: {path.name}")
    return tuple((entity(match.group(name)) for name in ("subject", "session", "run")))


def find_clean_files(root: Path) -> list[Path]:
    files = sorted(root.glob("derivatives/preprocessed/raw/**/*_eeg_clean.fif"))
    if not files:
        raise FileNotFoundError("No NOD derivatives/preprocessed/raw/*_eeg_clean.fif files")
    identities = [run_identity(path) for path in files]
    if len(set(identities)) != len(files):
        raise ValueError("Duplicate NOD subject/session/run clean FIF files")
    return files


def split_classes(
    classes, test_fraction: float, validation_fraction: float, seed: int
) -> dict[str, str]:
    """Fixed leave-concept-out split, independent of row order and model seed."""
    groups = sorted({str(item) for item in classes})
    if len(groups) < 3:
        raise ValueError("Need at least three ImageNet concepts to form train/val/test")
    train, test = train_test_split(groups, test_size=test_fraction, random_state=seed)
    train, val = train_test_split(
        train, test_size=validation_fraction / (1 - test_fraction), random_state=seed
    )
    return {
        group: phase
        for phase, values in (("train", train), ("val", val), ("test", test))
        for group in values
    }


def validate_rows(rows: list[dict]) -> dict:
    sample_ids, image_splits, class_splits = (set(), {}, {})
    counts = Counter()
    for row in rows:
        if row["sample_id"] in sample_ids:
            raise ValueError(f"Duplicate sample ID: {row['sample_id']}")
        sample_ids.add(row["sample_id"])
        counts[row["split"]] += 1
        image_splits.setdefault(row["target_id"], set()).add(row["split"])
        class_splits.setdefault(str(row["class_id"]), set()).add(row["split"])
    if any((len(value) != 1 for value in image_splits.values())):
        raise ValueError("Repeated image IDs cross a split")
    if any((len(value) != 1 for value in class_splits.values())):
        raise ValueError("ImageNet concepts cross a split")
    if set(counts) != {"train", "val", "test"}:
        raise ValueError(f"Empty split: {dict(counts)}")
    return {
        phase: {
            "samples": counts[phase],
            "images": sum((phase in value for value in image_splits.values())),
            "classes": sum((phase in value for value in class_splits.values())),
        }
        for phase in ("train", "val", "test")
    }


class CacheWriter:
    """Write bounded-size NumPy shards, with metadata as the completion marker."""

    def __init__(self, root: Path, shard_size: int = 128):
        if root.exists():
            raise FileExistsError(
                f"NOD cache already exists: {root}; use a new cache_root to rebuild"
            )
        root.mkdir(parents=True)
        self.root, self.shard_size = (root, shard_size)
        self.buffer, self.rows, self.shards, self.shape = ([], [], [], None)

    def add(self, eeg: np.ndarray, row: dict) -> None:
        eeg = np.asarray(eeg, dtype=np.float32)
        if eeg.ndim != 2 or not np.isfinite(eeg).all():
            raise ValueError("NOD cache requires finite EEG with channel x time layout")
        if self.shape is None:
            self.shape = list(eeg.shape)
        if list(eeg.shape) != self.shape:
            raise ValueError(f"Epoch shape changed from {self.shape} to {list(eeg.shape)}")
        self.buffer.append(eeg)
        self.rows.append(
            dict(row, shard=f"eeg-{len(self.shards):05d}.npy", row=len(self.buffer) - 1)
        )
        if len(self.buffer) == self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        filename = f"eeg-{len(self.shards):05d}.npy"
        path = self.root / filename
        np.save(path, np.stack(self.buffer), allow_pickle=False)
        self.shards.append({"file": filename, "samples": len(self.buffer)})
        self.buffer.clear()

    def finish(self, metadata: dict, targets: dict, report: dict) -> None:
        self.flush()
        validate_rows(self.rows)
        if set(targets) != {row["target_id"] for row in self.rows}:
            raise ValueError("EEG samples and target manifest disagree")
        write_rows(self.root / "samples.jsonl", self.rows)
        write_json(self.root / "targets.json", targets)
        metadata.update(schema_version=1, shape=self.shape, shards=self.shards)
        metadata["cache_id"] = uuid4().hex
        write_json(self.root / "metadata.json", metadata)


def event_table(root: Path, subject: str, session: str, run: str) -> pd.DataFrame:
    path = root / "derivatives" / "detailed_events" / f"sub-{int(subject):02d}_events.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    table = pd.read_csv(path, dtype={"image_id": str, "class_id": str})
    needed = {"subject", "session", "run", "image_id", "class_id", "class", "super_class"}
    if missing := (needed - set(table.columns)):
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    selected = table[
        (table["subject"].map(entity) == subject)
        & (table["session"].map(entity) == session)
        & (table["run"].map(entity) == run)
    ].reset_index(drop=True)
    if selected.empty:
        raise ValueError(f"No detailed event rows for sub-{subject}, ses-{session}, run-{run}")
    return selected


def _channel_positions(raw, names: list[str]) -> list[list[float]]:
    positions = []
    for name in names:
        loc = np.asarray(raw.info["chs"][raw.ch_names.index(name)]["loc"][:3], dtype=float)
        if not np.isfinite(loc).all() or np.allclose(loc, 0):
            raise ValueError(f"NOD EEG channel {name} has no usable position in the FIF metadata")
        positions.append(loc.tolist())
    return positions


def _recording_statistics(data: np.ndarray) -> dict:
    """Record statistics needed by NeuralBench normalizers, never fit on labels."""
    median = np.median(data, axis=1)
    q25, q75 = np.percentile(data, (25, 75), axis=1)
    iqr = q75 - q25
    std = np.std(data, axis=1)
    if np.any(iqr <= 0) or np.any(std <= 0) or (not np.isfinite([*median, *iqr, *std]).all()):
        raise ValueError("Degenerate recording-level normalizer statistics")
    return {
        "median": median.tolist(),
        "iqr": iqr.tolist(),
        "mean": data.mean(axis=1).tolist(),
        "std": std.tolist(),
    }


def prepare(cfg: dict) -> dict:
    import mne

    root = Path(cfg["dataset_root"])
    writer = CacheWriter(cache_root(cfg))
    files = find_clean_files(root)
    targets, source_files, normalizers = ({}, [], {})
    expected_rate = float(cfg["data"]["expected_frequency"])
    low, high = map(float, cfg["data"]["bandpass"])
    epoch_start, epoch_end = map(float, cfg["data"]["epoch"])
    baseline = tuple(map(float, cfg["data"]["baseline"]))
    channel_info = None
    counts = Counter()
    for path in files:
        subject, session, run = run_identity(path)
        print(f"Preparing {path.name}", flush=True)
        raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
        if not np.isclose(raw.info["sfreq"], expected_rate):
            raise ValueError(f"{path}: expected {expected_rate} Hz, got {raw.info['sfreq']}")
        if not (np.isclose(raw.info["highpass"], low) and np.isclose(raw.info["lowpass"], high)):
            raise ValueError(
                f"{path}: expected released {low}--{high} Hz clean data; do not re-filter"
            )
        events, event_id = mne.events_from_annotations(raw, verbose=False)
        if "stim_on" not in event_id:
            raise ValueError(f"{path}: stim_on annotation missing")
        events = events[events[:, 2] == event_id["stim_on"]]
        raw.pick("eeg")
        if not raw.ch_names or not np.isfinite(raw.get_data()).all():
            raise ValueError(f"{path}: no finite EEG channels")
        recording_id = f"sub-{int(subject):02d}/ses-{int(session):02d}/run-{int(run):02d}"
        stats = _recording_statistics(raw.get_data())
        normalizers[recording_id] = stats
        if channel_info is None:
            channel_info = {
                "channel_names": raw.ch_names,
                "channel_positions": _channel_positions(raw, raw.ch_names),
                "position_unit": "m",
                "coordinate_frame": "head",
                "valid_channels": len(raw.ch_names),
            }
        elif raw.ch_names != channel_info["channel_names"]:
            raise ValueError(f"{path}: EEG channel order differs from the first NOD recording")
        details = event_table(root, subject, session, run)
        if len(events) != len(details):
            raise ValueError(
                f"{path}: {len(events)} stim_on events but {len(details)} detailed rows"
            )
        epochs = mne.Epochs(
            raw,
            events,
            tmin=epoch_start,
            tmax=epoch_end,
            baseline=baseline,
            preload=True,
            verbose=False,
        )
        data = epochs.get_data(copy=True)
        if data.shape[0] != len(details) or not np.isfinite(data).all():
            raise ValueError(f"{path}: invalid epoch extraction")
        source_files.append({"path": str(path), "recording_id": recording_id})
        for index, (eeg, item) in enumerate(zip(data, details.to_dict("records"))):
            image_id = str(item["image_id"])
            image = root / "stimuli" / "ImageNet" / f"{image_id}.JPEG"
            if not image.is_file():
                raise FileNotFoundError(f"Missing NOD stimulus: {image}")
            target_id = image_id
            targets.setdefault(
                target_id,
                {
                    "image": str(image),
                    "image_id": image_id,
                    "class_id": str(item["class_id"]),
                    "class": str(item["class"]),
                    "super_class": str(item["super_class"]),
                },
            )
            if targets[target_id]["class_id"] != str(item["class_id"]):
                raise ValueError(f"Image ID {image_id} has conflicting ImageNet concepts")
            writer.add(
                eeg,
                {
                    "sample_id": f"{recording_id}/trial-{index:03d}",
                    "subject": f"sub-{int(subject):02d}",
                    "session": int(session),
                    "run": int(run),
                    "recording_id": recording_id,
                    "target_id": target_id,
                    "class_id": str(item["class_id"]),
                    "valid_length": eeg.shape[-1],
                    "split": "unassigned",
                },
            )
            counts[recording_id] += 1
    assignments = split_classes(
        (item["class_id"] for item in targets.values()),
        cfg["data"]["split"]["test_fraction"],
        cfg["data"]["split"]["validation_fraction"],
        cfg["data"]["split"]["seed"],
    )
    for row in writer.rows:
        row["split"] = assignments[row["class_id"]]
    writer.finish(
        {
            "dataset": "nod_eeg",
            "modality": "image",
            "frequency": expected_rate,
            "preprocessing": "released_clean_0.1_100_then_epoch_-0.1_0.8_baseline_-0.1_0",
            "source_config": cfg["data"],
            "recording_normalizers": normalizers,
            **channel_info,
        },
        targets,
        {
            "clean_files": len(files),
            "trials_per_recording": dict(counts),
            "released_epoch_files_used": False,
        },
    )
    return {
        "cache": str(cache_root(cfg)),
        "clean_files": len(files),
        "trials": len(writer.rows),
        "targets": len(targets),
        "shape": writer.shape,
    }
