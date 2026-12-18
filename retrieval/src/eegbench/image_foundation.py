"""Author-approved Foundation input branch: ATM trials, official model statistics.

Unlike the Task-Specific branch, these inputs are never MVNN-whitened. Continuous
recording processing is delegated to pinned NeuralSet, before ATM trial extraction.
"""

from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .config import FOUNDATION_MODELS, UPSTREAM_COMMITS, dataset_config
from .io import read_json, read_rows


def model_neuro_config(upstream_root, name):
    from neuralbench.registry import load_yaml_config

    path = Path(upstream_root) / "neuroai/neuralbench-repo/neuralbench/models" / f"{name}.yaml"
    return load_yaml_config(path)["data"]["neuro"]


def foundation_epochs(path, channels, neuro, partition, seed=20200220):
    """Apply official continuous preprocessing, then ATM's trial rules.

    This deliberately cannot call ATM's disk-oriented ``epoching`` function:
    that function rebuilds the raw recording and resamples every input to
    250 Hz.  Here the official Foundation extractor must run first, so the
    equivalent event filtering, -0.2--1.0 s epoch, baseline, [0, 1) window,
    condition ordering, and repeat sampling are applied to the processed Raw.
    """
    import mne
    from neuralset.extractors.neuro import EegExtractor
    from sklearn.utils import shuffle

    source = np.load(path, allow_pickle=True).item()
    original_rate = float(source["sfreq"])
    raw = mne.io.RawArray(
        source["raw_eeg_data"],
        mne.create_info(source["ch_names"], original_rate, source["ch_types"]),
        verbose=False,
    )
    source_info = {k: source.get(k) for k in ("sfreq", "highpass", "lowpass")}
    source_info = {k: float(v) if v is not None else None for k, v in source_info.items()}
    if not np.isfinite(raw.get_data(picks=channels)).all():
        raise ValueError("Nonfinite real EEG in source recording")
    with raw.info._unlock():
        for key in ("highpass", "lowpass"):
            if source_info[key] is not None:
                raw.info[key] = source_info[key]
    del source
    events = mne.find_events(raw, stim_channel="stim", verbose=False)
    events = events[events[:, 2] != 99999]
    raw.pick(channels)
    extractor = EegExtractor(**neuro, picks=tuple(channels), mne_cpus=1)
    processed = extractor._preprocess_raw(raw, SimpleNamespace(frequency=original_rate))
    raw = processed.to_native()
    rate = float(neuro["frequency"])
    events[:, 0] = np.round(events[:, 0] * rate / original_rate).astype(int)
    epochs = mne.Epochs(
        raw, events, tmin=-0.2, tmax=1.0, baseline=(None, 0), preload=True, verbose=False
    )
    del raw, processed
    times = epochs.times
    selected_times = (times >= 0) & (times < 1.0)
    data = epochs.get_data()[:, :, selected_times]
    conditions = epochs.events[:, 2]
    if data.shape[-1] != int(rate):
        raise ValueError("Foundation input does not cover one second at its native model rate")
    if neuro.get("scale_factor") is not None:
        data *= neuro["scale_factor"]
    if neuro.get("clamp") is not None:
        data = np.clip(data, -neuro["clamp"], neuro["clamp"])
    repeats = 20 if partition == "test" else 2
    ids = np.unique(conditions)
    grouped = np.stack(
        [
            data[
                shuffle(np.where(conditions == condition)[0], random_state=seed, n_samples=repeats)
            ]
            for condition in ids
        ]
    )
    return (grouped, ids, source_info)


def prepare_foundation_images(cfg):
    from .preprocessing import CacheWriter
    from .upstream import verify_runtime

    verify_runtime(Path(cfg["upstream_root"]))
    ds = dataset_config(cfg, "things_eeg")
    base = Path(cfg["cache_root"]) / "things_eeg"
    metadata = read_json(base / "metadata.json")
    if metadata.get("split_policy") != "neuralbench_things_timeline":
        raise ValueError("Prepare revised ATM cache before Foundation image inputs")
    rows = read_rows(base / "samples.jsonl")
    expected = {r["sample_id"]: r for r in rows}
    targets = read_json(base / "targets.json")
    for name in FOUNDATION_MODELS:
        writer = CacheWriter(Path(cfg["cache_root"]) / f"things_eeg_{name}")
        neuro = model_neuro_config(cfg["upstream_root"], name)
        for subject in ds["subjects"]:
            for session in range(1, ds["sessions"] + 1):
                for partition in ("training", "test"):
                    path = (
                        Path(ds["root"])
                        / "Raw_data"
                        / subject
                        / f"ses-{session:02d}"
                        / f"raw_eeg_{partition}.npy"
                    )
                    print(f"Preparing {name}: {subject}/ses-{session}/{partition}", flush=True)
                    data, ids, source_info = foundation_epochs(
                        path, metadata["channel_names"], neuro, partition
                    )
                    for condition, condition_id in zip(data, ids):
                        for repeat, epoch in enumerate(condition):
                            sample_id = f"{subject}/ses-{session}/{partition}/{int(condition_id)}/rep-{repeat}"
                            row = dict(expected[sample_id])
                            row.pop("shard")
                            row.pop("row")
                            row["valid_length"] = epoch.shape[-1]
                            writer.add(epoch, row)
                    del data
        if {r["sample_id"] for r in writer.rows} != set(expected):
            raise ValueError("Foundation and ATM trial coverage differ")
        info = {
            k: metadata[k]
            for k in (
                "dataset",
                "modality",
                "channel_names",
                "channel_positions",
                "position_unit",
                "coordinate_frame",
                "valid_channels",
                "montage",
                "split_policy",
            )
        }
        info.update(
            frequency=neuro["frequency"],
            preprocessing="foundation_recording_atm_trials_v2",
            foundation_model=name,
            neuro_config=neuro,
            source_config=ds,
            upstream=UPSTREAM_COMMITS["neuroai"],
            target_cache_relative="../things_eeg",
            target_cache_id=metadata["cache_id"],
            atm_trial_reference="ATM preprocessing_utils.epoching trial rules",
            atm_trial_reference_commit=UPSTREAM_COMMITS["ATM"],
            atm_trial_implementation="equivalent_on_officially_processed_raw",
        )
        writer.finish(
            info,
            targets,
            {
                "mvnn": False,
                "baseline": [-0.2, 0],
                "window_seconds": [0, 1],
                "source_unit": "V_as_NeuralFetch_Gifford2022Large",
            },
        )
