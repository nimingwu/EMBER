"""Adapt author-produced FieldTrip `dat` exports to NeuralBench input files."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.model_selection import train_test_split

from eegbench.io import file_hash
from eegbench.preprocessing import CacheWriter
from eegbench.input_processing import recording_statistics


def _field(obj, name):
    return getattr(obj, name) if hasattr(obj, name) else obj[name]


def _trials(path: Path):
    contents = loadmat(path, squeeze_me=True, struct_as_record=False)
    dat = contents.get("dat")
    if dat is None: raise ValueError(f"{path} must contain FieldTrip `dat` from the author pipeline")
    labels = [str(x) for x in np.atleast_1d(_field(dat, "label")).tolist()]
    raw_trials = np.asarray(_field(dat, "trial"))
    if raw_trials.dtype == object:
        trials = [np.asarray(x, dtype=np.float32) for x in raw_trials.reshape(-1)]
    elif raw_trials.ndim == 3:

        trials = [np.asarray(x, dtype=np.float32) for x in raw_trials]
    elif raw_trials.ndim == 2:
        trials = [np.asarray(raw_trials, dtype=np.float32)]
    else:
        raise ValueError(f"{path}: unexpected FieldTrip trial array shape {raw_trials.shape}")

    raw_time = np.asarray(_field(dat, "time"))
    if raw_time.dtype == object:
        time_vectors = [np.asarray(x, dtype=float).reshape(-1) for x in raw_time.reshape(-1)]
        if not time_vectors:
            raise ValueError(f"{path}: empty FieldTrip time field")
        time = time_vectors[0]
        if any(not np.array_equal(candidate, time) for candidate in time_vectors[1:]):
            raise ValueError(f"{path}: trials have inconsistent time vectors")
    else:

        time = np.asarray(raw_time, dtype=float).reshape(-1)
    rate = 1 / np.median(np.diff(time))
    if not np.isclose(rate, 500, atol=1): raise ValueError(f"{path}: expected author 500 Hz export, got {rate}")
    for trial in trials:
        if trial.ndim != 2 or trial.shape[-1] != len(time):
            raise ValueError(f"{path}: trial shape {trial.shape} does not match time vector length {len(time)}")
    trialinfo = np.asarray(_field(dat, "trialinfo"))
    if trialinfo.ndim == 1:
        trialinfo = trialinfo.reshape(1, -1)
    proc = contents.get("proc")
    if proc is None:
        raise ValueError(f"{path}: author export must retain its `proc` provenance")
    varnames = [str(item) for item in np.atleast_1d(_field(proc, "varnames")).tolist()]
    if "Order" not in varnames or trialinfo.shape != (len(trials), len(varnames)):
        raise ValueError(
            f"{path}: expected one trialinfo row per trial with author proc.varnames; "
            f"got {trialinfo.shape} for {len(trials)} trials and {varnames}"
        )
    orders = trialinfo[:, varnames.index("Order")].astype(int)
    if len(np.unique(orders)) != len(orders):
        raise ValueError(f"{path}: author trial Order values are not unique")
    return labels, trials, orders, rate, time


def _author_positions(labels: list[str], source: Path) -> dict:
    """Use the repository's EasyCap 61-electrode coordinates, including numeric labels."""
    table = pd.read_csv(source / "helpers" / "easycapM10-acti61_elec.sfp", sep=r"\s+", header=None,
                        names=["name", "x", "y", "z"])
    lookup = {str(row.name): [float(row.x) / 100, float(row.y) / 100, float(row.z) / 100]
              for row in table.itertuples(index=False)}
    missing = set(labels) - set(lookup)
    if missing:
        raise ValueError(f"Author EasyCap layout lacks channels {sorted(missing)}")
    return {"channel_names": labels, "channel_positions": [lookup[x] for x in labels],
            "position_unit": "m", "coordinate_frame": "head", "valid_channels": len(labels),
            "montage": "easycapM10-acti61_elec.sfp"}


def prepare(cfg: dict) -> dict:
    if cfg["data"]["required_export"] != "author_pipeline_0p1_100":
        raise ValueError("Brennan2019 requires the stated author-pipeline 0.1--100 Hz export")
    root, cache = Path(cfg["dataset_root"]), Path(cfg["cache_root"]) / cfg["dataset_id"]
    predictor = pd.read_csv(Path(cfg["source_code_root"]) / "preprocessing" / "AliceChapterOne-EEG.csv")
    if predictor.Order.duplicated().any():
        raise ValueError("Author word table has duplicate Order values")
    predictor_by_order = predictor.set_index("Order", verify_integrity=True)



    export = Path(cfg["export_root"])
    if not export.is_dir():
        raise FileNotFoundError(
            f"Missing {export}. Produce FieldTrip `dat` exports with the author pipeline "
            "and its final low-pass set to 100 Hz before invoking this adapter."
        )
    for subject in cfg["data"]["subjects"]:
        if not (export / f"{subject}.mat").is_file():
            raise FileNotFoundError(export / f"{subject}.mat")
        header = loadmat(export / f"{subject}.mat", variable_names=["benchmark_provenance"], squeeze_me=True, struct_as_record=False)
        provenance = header.get("benchmark_provenance")
        if provenance is None or str(provenance.unit) != "uV" or not np.array_equal(provenance.bandpass, [0.1, 100]):
            raise ValueError(f"{subject}: missing or incompatible author replay provenance")
    writer, targets, files = CacheWriter(cache), {}, []
    info, normalizers = None, {}
    sentences = sorted(set(predictor.Sentence.astype(int)))
    train_sentences = [s for s in sentences if s < cfg["data"]["test_sentence_start"]]
    train, val = train_test_split(train_sentences, test_size=cfg["data"]["validation_fraction"], random_state=cfg["data"]["split_seed"])
    for subject in cfg["data"]["subjects"]:
        path = export / f"{subject}.mat"; labels, trials, orders, rate, time = _trials(path)

        canonical = sorted(labels, key=lambda name: int(name))
        indices = [labels.index(name) for name in canonical]
        trials = [trial[indices] for trial in trials]
        labels = canonical

        trials = [trial * np.float32(1e-6) for trial in trials]
        normalizers[subject] = recording_statistics(np.concatenate(trials, axis=1), baseline_corrected=False)
        current = _author_positions(labels, Path(cfg["source_code_root"])) if info is None else info
        if info is not None and labels != info["channel_names"]: raise ValueError(f"{path}: channel order changed")
        info = current; files.append({"path": str(path), "sha256": file_hash(path)})


        epoch_start, epoch_stop = cfg["data"]["epoch"]
        epoch_idx = np.flatnonzero((time >= epoch_start - 1e-9) & (time <= epoch_stop + 1e-9))
        if not len(epoch_idx) or not np.isclose(time[epoch_idx[0]], epoch_start, atol=1 / rate):
            raise ValueError(f"{path}: export does not cover configured epoch start {epoch_start}s")
        if not np.isclose(time[epoch_idx[-1]], epoch_stop, atol=1 / rate):
            raise ValueError(f"{path}: export does not cover configured epoch stop {epoch_stop}s")
        if cfg["data"]["baseline"] is not None:
            raise ValueError("Brennan author preprocessing has no baseline correction")
        missing_orders = sorted(set(orders) - set(predictor_by_order.index))
        if missing_orders:
            raise ValueError(f"{path}: trial Orders absent from the author word table: {missing_orders[:10]}")
        for index, (eeg, order) in enumerate(zip(trials, orders)):
            if eeg.shape[0] != len(labels) or not np.isfinite(eeg).all(): raise ValueError(f"{path}: invalid trial {index}")
            eeg = eeg[:, epoch_idx].copy()
            word = predictor_by_order.loc[int(order)]
            segment = int(word.Segment); target_id = f"segment-{segment:02d}/order-{int(order):04d}"
            sentence = int(word.Sentence)
            split = "test" if sentence >= cfg["data"]["test_sentence_start"] else "val" if sentence in val else "train"
            targets.setdefault(target_id, {"audio": str(root / "audio" / f"DownTheRabbitHoleFinal_SoundFile{segment}.wav"), "onset": float(word.onset), "word": str(word.Word), "segment": segment})
            writer.add(eeg, {"sample_id": f"{subject}/trial-{index:05d}", "subject": subject, "recording_id": subject, "sentence": sentence, "target_id": target_id, "valid_length": eeg.shape[-1], "split": split})
    writer.finish({"dataset": cfg["dataset_id"], "modality": "audio", "frequency": 500.0, "preprocessing": "author_cleaning_and_author_epoch_-0.3_1.0_no_baseline_then_final_0.1_100", "split_policy": "stimulus_disjoint", "source_files": files, "input_protocol":"neuralbench_amplitude_v1", "eeg_unit":"V", "recording_normalizers":normalizers, "normalizer_scope":"author_retained_epochs_concatenated_per_subject", **info}, targets, {"author_final_40hz_used": False, "test_sentence_start": cfg["data"]["test_sentence_start"]})
    return {"cache": str(cache), "samples": len(writer.rows), "targets": len(targets)}
