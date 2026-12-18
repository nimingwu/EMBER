"""Dataset preparation. Output EEG always has channel × time layout.

ATM's epoching function is called from the pinned repository. GLIM's sentence
processing is re-expressed as small functions with explicit rejection reasons.
Dataset-specific input settings are described in the task READMEs.
"""

from __future__ import annotations
from uuid import uuid4
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy import signal
from .config import UPSTREAM_COMMITS, dataset_config
from .io import read_json, write_json, write_rows
from .splits import canonical_text, split_groups, text_id, things_timeline_splits, validate_splits


def channel_metadata(names: list[str], montage: str, valid_channels: int | None = None) -> dict:
    import mne

    if len(set(names)) != len(names):
        raise ValueError("Channel names must be unique and in data order")
    standard = mne.channels.make_standard_montage(montage)
    positions = standard.get_positions()["ch_pos"]
    n_real = valid_channels if valid_channels is not None else len(names)
    missing = set(names[:n_real]) - positions.keys()
    if missing:
        raise ValueError(f"Channels missing from {montage}: {sorted(missing)}")
    info = mne.create_info(names[:n_real], sfreq=128, ch_types="eeg")
    info.set_montage(standard)
    coords = [channel["loc"][:3].tolist() for channel in info["chs"]]
    coords += [[0.0, 0.0, 0.0]] * (len(names) - n_real)
    return {
        "channel_names": names,
        "channel_positions": coords,
        "position_unit": "m",
        "coordinate_frame": "head",
        "valid_channels": n_real,
        "montage": montage,
    }


class CacheWriter:
    """Bound memory use by writing fixed-size shards instead of one giant pickle."""

    def __init__(self, root: Path, shard_size: int = 128):
        self.root = root
        self.shard_size = shard_size
        self.buffer = []
        self.rows = []
        self.shards = []
        self.shape = None
        root.mkdir(parents=True, exist_ok=False)

    def add(self, eeg: np.ndarray, row: dict):
        eeg = np.asarray(eeg, dtype=np.float32)
        if eeg.ndim != 2 or not np.isfinite(eeg).all():
            raise ValueError("Cache expects finite channel × time EEG")
        if self.shape is None:
            self.shape = list(eeg.shape)
        if list(eeg.shape) != self.shape:
            raise ValueError("Every sample in a dataset must have the same shape")
        row = dict(row, shard=f"eeg-{len(self.shards):05d}.npy", row=len(self.buffer))
        self.buffer.append(eeg)
        self.rows.append(row)
        if len(self.buffer) == self.shard_size:
            self.flush()

    def flush(self):
        if self.buffer:
            filename = f"eeg-{len(self.shards):05d}.npy"
            path = self.root / filename
            np.save(path, np.stack(self.buffer), allow_pickle=False)
            self.shards.append({"file": filename, "samples": len(self.buffer)})
            self.buffer.clear()

    def finish(self, metadata: dict, targets: dict, report: dict):
        self.flush()
        validate_splits(self.rows, metadata.get("split_policy", "stimulus_disjoint"))
        if set(targets) != {row["target_id"] for row in self.rows}:
            raise ValueError("Targets and EEG manifest disagree")
        write_rows(self.root / "samples.jsonl", self.rows)
        write_json(self.root / "targets.json", targets)
        metadata.update(schema_version=1, shape=self.shape, shards=self.shards)
        metadata["cache_id"] = uuid4().hex
        write_json(self.root / "metadata.json", metadata)


def preprocess_glim(eeg: np.ndarray) -> tuple[np.ndarray | None, int, str | None]:
    """GLIM STEP3: 500→128 Hz, 0.5–10 s inclusion, 104→128 channels, pad to 10 s.

    Remove the known empty 105th channel before checking finiteness. This accepts
    both all-zero and all-NaN empty channels, but never hides NaNs in real EEG.
    """
    eeg = np.asarray(eeg)
    if eeg.ndim != 2 or eeg.shape[0] != 105:
        return (None, 0, "missing_or_invalid_shape")
    last = eeg[-1]
    if not (np.all(last == 0) or np.all(np.isnan(last))):
        raise ValueError("Expected the 105th ZuCo channel to be empty; inspect channel order")
    eeg = eeg[:-1]
    if not np.isfinite(eeg).all():
        return (None, 0, "nonfinite_real_channels")
    if not 250 <= eeg.shape[1] <= 5000:
        return (None, 0, "duration_outside_0.5_to_10_seconds")
    length = int(eeg.shape[1] * 128 / 500)
    resampled = signal.resample(eeg.astype(np.float32), length, axis=1)
    out = np.zeros((128, 1280), dtype=np.float32)
    out[:104, :length] = resampled
    return (out, length, None)


def iter_zuco_mat(path: Path, version: str):
    """Yield the actual stimulus and sentence-level rawData; never word-band features."""
    if version == "zuco1":
        from scipy.io import loadmat

        data = loadmat(path, squeeze_me=True, struct_as_record=False)["sentenceData"]
        for index, sentence in enumerate(np.atleast_1d(data)):
            yield (index, str(sentence.content), np.asarray(sentence.rawData))
    elif version == "zuco2":
        import h5py

        with h5py.File(path, "r") as mat:
            raw_refs = np.asarray(mat["sentenceData"]["rawData"]).reshape(-1)
            text_refs = np.asarray(mat["sentenceData"]["content"]).reshape(-1)
            if len(raw_refs) != len(text_refs):
                raise ValueError("ZuCo2 text/EEG length mismatch")
            for index, (raw_ref, text_ref) in enumerate(zip(raw_refs, text_refs)):
                codes = np.asarray(mat[text_ref]).reshape(-1)
                text = "".join((chr(int(char)) for char in codes))
                yield (index, text, np.asarray(mat[raw_ref], dtype=np.float32).T)
    else:
        raise ValueError(version)


def prepare_zuco(cfg: dict, name: str):
    ds = dataset_config(cfg, name)
    channels = read_json(ds["channel_file"])
    names = channels["channel_names"] if isinstance(channels, dict) else channels
    if len(names) != 104:
        raise ValueError("channel_file must identify the 104 real channels in rawData order")
    channel_info = channel_metadata(names + [f"PAD_{i:03d}" for i in range(24)], ds["montage"], 104)
    files = [
        (task, file)
        for task, directory in ds["tasks"].items()
        for file in sorted((Path(ds["root"]) / directory).glob("*.mat"))
    ]
    for task in ds["tasks"]:
        if not any((t == task for t, _ in files)):
            raise FileNotFoundError(f"No .mat files for {name}/{task}")
    writer = CacheWriter(Path(cfg["cache_root"]) / name)
    targets = {}
    dropped = Counter()
    for task, file in files:
        print(f"Preparing {name}/{task}/{file.name}", flush=True)
        subject = file.stem.split("_")[0].removeprefix("results")
        for index, text, eeg in iter_zuco_mat(file, name):
            eeg, valid_length, reason = preprocess_glim(eeg)
            if reason:
                dropped[reason] += 1
                continue
            text = canonical_text(text)
            uid = text_id(text)
            targets[uid] = {"text": text}
            writer.add(
                eeg,
                {
                    "sample_id": f"{name}/{task}/{file.stem}/{index}",
                    "subject": subject,
                    "task": task,
                    "target_id": uid,
                    "valid_length": valid_length,
                    "split": "unassigned",
                },
            )
    assignments = split_groups(
        targets, ds["test_fraction"], ds["validation_fraction"], ds["split_seed"]
    )
    for row in writer.rows:
        row["split"] = assignments[row["target_id"]]
    writer.finish(
        {
            "dataset": name,
            "modality": "text",
            "frequency": 128,
            "preprocessing": "glim_sentence_v1",
            "upstream": UPSTREAM_COMMITS["GLIM"],
            "source_config": ds,
            **channel_info,
        },
        targets,
        {"dropped": dict(dropped), "text_policy": "NFC+whitespace"},
    )


def mvnn_whitener(training_conditions: np.ndarray) -> np.ndarray:
    """ATM epochs-mode covariance; caller supplies the entire official training partition."""
    from sklearn.discriminant_analysis import _cov

    if not len(training_conditions):
        raise ValueError("No training conditions for MVNN")
    covariance = np.zeros((training_conditions.shape[2],) * 2, dtype=np.float64)
    for condition in training_conditions:
        covariance += np.mean([_cov(epoch.T, shrinkage="auto") for epoch in condition], axis=0)
    covariance /= len(training_conditions)
    values, vectors = np.linalg.eigh(covariance)
    if values.min() <= 0:
        raise ValueError("Non-positive MVNN covariance; inspect channels and units")
    return vectors * values ** (-0.5) @ vectors.T


def prepare_things(cfg: dict):
    from .upstream import atm_module

    ds = dataset_config(cfg, "things_eeg")
    table = pd.read_csv(ds["stimulus_csv"], keep_default_na=False)
    required = {"partition", "condition_id", "image", "concept"}
    if not required.issubset(table.columns):
        raise ValueError(f"stimulus_csv requires {sorted(required)}")
    if set(table.partition) != {"training", "test"}:
        raise ValueError("Stimulus partitions must be training and test")
    if table.duplicated(["partition", "condition_id"]).any():
        raise ValueError("Duplicate image condition IDs")
    tables = {
        part: table[table.partition == part].set_index("condition_id")
        for part in ("training", "test")
    }
    if set(tables["training"].concept) & set(tables["test"].concept):
        raise ValueError("Official train/test image concepts overlap")
    if ds["validation_group"] != "timeline":
        raise ValueError("Revised ThingsEEG preparation requires NeuralBench timeline splitting")
    assignments = things_timeline_splits(
        ds["subjects"], ds["sessions"], ds["validation_fraction"], ds["split_seed"]
    )
    targets = {}
    for row in table.itertuples():
        path = (Path(ds["image_root"]) / row.image).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        uid = f"{row.partition}/{row.condition_id}"
        targets[uid] = {"image": str(path), "concept": row.concept}
    module = atm_module(Path(cfg["upstream_root"]))
    writer = CacheWriter(Path(cfg["cache_root"]) / "things_eeg")
    channel_info = None
    for subject in ds["subjects"]:
        args = SimpleNamespace(
            sub=int(subject.removeprefix("sub-")),
            n_ses=ds["sessions"],
            sfreq=250,
            mvnn_dim="epochs",
            project_dir=ds["root"],
        )
        print(f"Epoching {subject} with pinned ATM code", flush=True)
        test, test_ids, names, times = module.epoching(args, "test", 20200220)
        train, train_ids, train_names, _ = module.epoching(args, "training", 20200220)
        if list(names) != list(train_names) or len(names) != 63:
            raise ValueError("ATM channel order mismatch")
        current_info = channel_metadata(list(names), ds["montage"])
        if channel_info is not None and current_info != channel_info:
            raise ValueError("Channel metadata varies across subjects")
        channel_info = current_info
        for session, (tr, te, tr_ids, te_ids) in enumerate(zip(train, test, train_ids, test_ids)):
            cropped_times = times[50:]
            if tr.shape[-1] != len(cropped_times) or abs(cropped_times[0]) > 0.0041:
                raise ValueError("Unexpected ATM time axis")
            whitener = mvnn_whitener(tr)
            np.save(writer.root / f"mvnn-{subject}-{session + 1}.npy", whitener)
            for part, data, condition_ids in (("training", tr, tr_ids), ("test", te, te_ids)):
                for condition, condition_id in zip(data, condition_ids):
                    condition_id = int(condition_id)
                    uid = f"{part}/{condition_id}"
                    if uid not in targets:
                        raise ValueError(f"Missing stimulus mapping {uid}")
                    phase, timeline = assignments[
                        subject, session + 1, "train" if part == "training" else "test"
                    ]
                    whitened = condition.transpose(0, 2, 1) @ whitener
                    for repeat, epoch in enumerate(whitened.transpose(0, 2, 1)):
                        writer.add(
                            epoch,
                            {
                                "sample_id": f"{subject}/ses-{session + 1}/{uid}/rep-{repeat}",
                                "subject": subject,
                                "session": session + 1,
                                "timeline": timeline,
                                "target_id": uid,
                                "split": phase,
                                "valid_length": epoch.shape[-1],
                            },
                        )
        del train, test
    used = {row["target_id"] for row in writer.rows}
    if used != set(targets):
        raise ValueError("EEG condition coverage does not match the stimulus table")
    writer.finish(
        {
            "dataset": "things_eeg",
            "modality": "image",
            "frequency": 250,
            "preprocessing": "atm_epochs_official_training_mvnn_v2",
            "split_policy": "neuralbench_things_timeline",
            "upstream": UPSTREAM_COMMITS["ATM"],
            "source_config": ds,
            **channel_info,
        },
        targets,
        {
            "mvnn_fit": "official_training_partition_per_subject_session_including_validation",
            "test_repetitions": "individual_EEG_then_NeuralBench_prediction_mean",
        },
    )


def prepare(cfg: dict, name: str):
    if name == "things_eeg":
        prepare_things(cfg)
    else:
        prepare_zuco(cfg, name)
