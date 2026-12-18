"""Faithful BIDS implementation of the dataset's 0.1--100 Hz preprocessing."""

from __future__ import annotations
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from eegbench.preprocessing import CacheWriter, channel_metadata
from eegbench.input_processing import recording_statistics

_FLIP = re.compile("_(?:horflip|vertflip|horvertflip)(?=_short|\\.)", re.I)


def _family(name: str) -> str:
    """Keep all mirrored variants of one action video in the same split."""
    return _FLIP.sub("", Path(name).name).removesuffix("_short_600ms.mp4")


def _resolve_stimulus(root: Path, relative: str) -> Path:
    """Resolve BIDS stimulus paths despite case-only differences on Linux."""
    parts = [part for part in relative.replace("\\", "/").split("/") if part not in ("", ".")]
    if any((part == ".." for part in parts)):
        raise ValueError(f"Stimulus path escapes the experiment directory: {relative}")
    current = root
    for part in parts:
        exact = current / part
        if exact.exists():
            current = exact
            continue
        matches = [
            candidate
            for candidate in current.iterdir()
            if candidate.name.casefold() == part.casefold()
        ]
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected one case-insensitive match for {part!r} in {current}, found {len(matches)}"
            )
        current = matches[0]
    if not current.is_file():
        raise FileNotFoundError(current)
    return current


def prepare(cfg: dict) -> dict:
    import mne

    root, cache = (Path(cfg["dataset_root"]), Path(cfg["cache_root"]) / cfg["dataset_id"])
    bdfs = sorted(root.glob("sub-*/eeg/*_eeg.bdf"))
    if not bdfs:
        raise FileNotFoundError("No BIDS BDF recordings")
    writer, targets, files, info = (CacheWriter(cache), {}, [], None)
    normalizers = {}
    stimulus_root = root / "code" / "experiment_files"
    resolved_stimuli: dict[str, Path] = {}
    montage = mne.channels.make_standard_montage("biosemi64")
    preprocessing_jobs = int(cfg["data"].get("preprocessing_jobs", 8))
    acquisition_channels = [f"A{i}" for i in range(1, 33)] + [f"B{i}" for i in range(1, 33)]
    channel_mapping = dict(zip(acquisition_channels, montage.ch_names, strict=True))
    reference_epochs = root / "derivatives" / "mne" / "sub-01_mne_epo.fif"
    if reference_epochs.is_file():
        reference_names = mne.read_epochs(reference_epochs, preload=False, verbose=False).ch_names
        if reference_names != montage.ch_names:
            raise ValueError("BioSemi64 channel order differs from the authors' released epochs")
    for bdf_index, bdf in enumerate(bdfs, start=1):
        subject = bdf.parents[1].name
        events_file = bdf.with_name(bdf.name.replace("_eeg.bdf", "_events.tsv"))
        table = pd.read_csv(events_file, sep="\t")
        required = {"onsetsample", "istarget", "stimname", "stim", "stimdur"}
        if missing := (required - set(table)):
            raise ValueError(f"{events_file}: missing {sorted(missing)}")
        table = table[
            table.istarget.astype(int).eq(0) | bool(cfg["data"]["include_targets"])
        ].reset_index(drop=True)
        print(f"PREPARE_START {bdf_index}/{len(bdfs)} {subject} events={len(table)}", flush=True)
        raw = mne.io.read_raw_bdf(bdf, preload=True, verbose=False).pick("eeg")
        if raw.ch_names != acquisition_channels:
            raise ValueError(f"{bdf}: unexpected BioSemi acquisition channel order {raw.ch_names}")
        raw.rename_channels(channel_mapping)
        raw.set_montage(montage, on_missing="raise")
        raw.set_eeg_reference("average", verbose=False)
        raw.filter(*cfg["data"]["bandpass"], n_jobs=preprocessing_jobs, verbose=False)
        onset_values = table.onsetsample.to_numpy(dtype=float)
        if (
            not np.isfinite(onset_values).all()
            or not np.equal(onset_values, np.round(onset_values)).all()
        ):
            raise ValueError(f"{events_file}: onsetsample must contain finite integer samples")
        onset = onset_values.astype(np.int64)
        events = np.c_[onset, np.zeros(len(onset), int), np.ones(len(onset), int)]
        epochs = mne.Epochs(
            raw,
            events,
            tmin=cfg["data"]["epoch"][0],
            tmax=cfg["data"]["epoch"][1],
            baseline=tuple(cfg["data"]["baseline"]),
            detrend=0,
            proj=False,
            preload=True,
            verbose=False,
        )
        if len(epochs) != len(table):
            raise ValueError(f"{bdf}: BIDS event table and epochs differ")
        epochs.resample(cfg["data"]["output_frequency"], n_jobs=preprocessing_jobs, verbose=False)
        raw.resample(cfg["data"]["output_frequency"], n_jobs=preprocessing_jobs, verbose=False)
        normalizers[subject] = recording_statistics(raw.get_data(), baseline_corrected=True)
        names = raw.ch_names
        current = channel_metadata(names, "biosemi64")
        if info is not None and names != info["channel_names"]:
            raise ValueError(f"{bdf}: channel order changed")
        info = current
        files += [{"path": str(bdf)}, {"path": str(events_file)}]
        for n, (eeg, row) in enumerate(
            zip(epochs.get_data(copy=True), table.itertuples(index=False))
        ):
            name = str(row.stimname)
            relative = str(row.stim).replace("\\", "/")
            if relative not in resolved_stimuli:
                resolved_stimuli[relative] = _resolve_stimulus(stimulus_root, relative)
            video = resolved_stimuli[relative]
            target_id = Path(name).stem
            targets.setdefault(
                target_id,
                {"video": str(video), "duration": float(row.stimdur), "family": _family(name)},
            )
            writer.add(
                eeg,
                {
                    "sample_id": f"{subject}/trial-{n:04d}",
                    "subject": subject,
                    "recording_id": subject,
                    "target_id": target_id,
                    "group": _family(name),
                    "valid_length": eeg.shape[-1],
                    "split": "unassigned",
                },
            )
        print(
            f"PREPARE_DONE {bdf_index}/{len(bdfs)} {subject} kept_events={len(table)}", flush=True
        )
    groups = sorted({x["family"] for x in targets.values()})
    train, test = train_test_split(
        groups, test_size=cfg["data"]["test_fraction"], random_state=cfg["data"]["split_seed"]
    )
    train, val = train_test_split(
        train,
        test_size=cfg["data"]["validation_fraction"] / (1 - cfg["data"]["test_fraction"]),
        random_state=cfg["data"]["split_seed"],
    )
    assignments = {g: "train" for g in train} | {g: "val" for g in val} | {g: "test" for g in test}
    for row in writer.rows:
        row["split"] = assignments[row["group"]]
    writer.finish(
        {
            "dataset": cfg["dataset_id"],
            "modality": "video",
            "frequency": float(cfg["data"]["output_frequency"]),
            "preprocessing": "BIDS_average_reference_0.1_100_native_epoch_baseline_then_resample",
            "preprocessing_order": [
                "average_reference",
                "continuous_bandpass",
                "native_rate_epoch_and_baseline",
                "epoch_resample",
            ],
            "split_policy": "stimulus_disjoint",
            "input_protocol": "neuralbench_amplitude_v1",
            "eeg_unit": "V",
            "recording_normalizers": normalizers,
            **info,
        },
        targets,
        {
            "split_group": "unflipped_video_family",
            "event_source": "BIDS onsetsample; author code repairs raw trigger omissions from timing",
            "channel_mapping": channel_mapping,
            "mapping_reference": "BioSemi64 montage order verified against derivatives/mne/sub-01_mne_epo.fif",
        },
    )
    return {"cache": str(cache), "samples": len(writer.rows), "targets": len(targets)}
