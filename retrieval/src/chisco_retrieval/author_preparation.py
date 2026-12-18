"""Import released imagined-speech epochs; never refit or refilter EEG."""

from pathlib import Path
import pickle
import filecmp
import re
import os
import tempfile
import shutil
from filelock import FileLock
import numpy as np
from sklearn.model_selection import train_test_split
from eegbench.io import read_json
from eegbench.preprocessing import CacheWriter
from eegbench.input_processing import recording_statistics


def prepare(cfg):
    import mne

    root = Path(cfg["dataset_root"]) / "derivatives"
    pkls, fifs = (root / "preprocessed_pkl", root / "preprocessed_fif")
    files = sorted(pkls.glob("sub-*/eeg/*_task-imagine_*_eeg.pkl"))
    if not files:
        raise FileNotFoundError("No released imagined-speech PKLs")
    cache = Path(cfg["cache_root"]) / cfg["dataset_id"]
    cache.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cache.parent / (cache.name + ".prepare.lock"))):
        if cache.exists():
            meta = read_json(cache / "metadata.json")
            if meta.get("import_config") != cfg:
                raise ValueError("Existing author cache configuration differs")
            return {"cache": str(cache), "reused": True}
        stage = Path(tempfile.mkdtemp(prefix=cache.name + ".import-", dir=cache.parent))
        try:
            result = _import(cfg, files, pkls, fifs, stage / "cache", mne)
            os.rename(stage / "cache", cache)
            result["cache"] = str(cache)
            return result
        finally:
            shutil.rmtree(stage)


def _import(cfg, files, pkls, fifs, destination, mne):
    writer = CacheWriter(destination)
    targets, normalizers, seen, duplicates = ({}, {}, {}, [])
    canonical = None
    for index, path in enumerate(files, 1):
        candidates = seen.setdefault(path.stat().st_size, [])
        duplicate = next((p for p in candidates if filecmp.cmp(path, p, shallow=False)), None)
        if duplicate is not None:
            duplicates.append({"path": str(path), "duplicate_of": str(duplicate)})
            continue
        candidates.append(path)
        subject = path.parts[-3]
        peer = fifs / path.relative_to(pkls).with_suffix(".fif")
        if not peer.exists():
            run = int(re.search("run-(\\d+)", path.name).group(1))
            matches = [
                f
                for f in (fifs / subject).glob("eeg/*_task-imagine_*_eeg.fif")
                if int(re.search("run-(\\d+)", f.name).group(1)) == run
            ]
            if len(matches) == 1:
                peer = matches[0]
        has_peer = peer.exists()
        if not has_peer:
            peer = sorted((fifs / subject).glob("eeg/*_task-imagine_*_eeg.fif"))[0]
        epochs = mne.read_epochs(peer, preload=False, verbose=False)
        picks = mne.pick_types(epochs.info, eeg=True, eog=False, stim=False, exclude=[])
        names = [epochs.ch_names[i] for i in picks]
        positions = np.array([epochs.info["chs"][i]["loc"][:3] for i in picks])
        if not np.isfinite(positions).all():
            raise ValueError(f"Missing channel coordinates: {peer}")
        if (
            epochs.info["sfreq"] != 500
            or len(epochs.times) != 1651
            or (not np.allclose([epochs.tmin, epochs.tmax], [5, 8.3]))
        ):
            raise ValueError(f"Unexpected author epoch timing: {peer}")
        if canonical is None:
            canonical = {
                "channel_names": names,
                "channel_positions": positions.tolist(),
                "position_unit": "m",
                "coordinate_frame": "head",
                "valid_channels": len(names),
            }
        if names != canonical["channel_names"] or not np.allclose(
            positions, canonical["channel_positions"], atol=1e-06
        ):
            raise ValueError(f"Author EEG layout differs: {peer}")
        if not has_peer and list(picks) != list(range(122)):
            raise ValueError("Cannot infer missing-FIF EEG channel indexing")
        with path.open("rb") as stream:
            records = pickle.load(stream)
        if not records:
            raise ValueError(f"Empty released PKL: {path}")
        texts = [r["text"] for r in records]
        if any((not isinstance(t, str) or not t.strip() for t in texts)):
            raise ValueError(f"Invalid author sentence: {path}")
        if has_peer:
            if (
                len(epochs) != len(records)
                or epochs.metadata is None
                or list(epochs.metadata.iloc[:, 0]) != texts
            ):
                raise ValueError(f"FIF/PKL sentence alignment differs: {path}")
        arrays = [np.asarray(r["input_features"]) for r in records]
        if any((a.shape != (1, len(epochs.ch_names), 1651) for a in arrays)):
            raise ValueError(f"Unexpected released PKL shape: {path}")
        if has_peer:
            if not np.allclose(
                arrays[0][0, picks],
                epochs[0].get_data(verbose=False)[0, picks],
                rtol=1e-05,
                atol=1e-10,
            ):
                raise ValueError(f"FIF/PKL EEG values or units differ: {path}")
        data = np.stack([a[0, picks] for a in arrays])
        if not np.isfinite(data).all():
            raise ValueError(f"Nonfinite released EEG: {path}")
        recording = f"{subject}/{path.stem}"
        normalizers[recording] = recording_statistics(
            np.concatenate(data, axis=1), baseline_corrected=epochs.baseline is not None
        )
        for i, (signal, text) in enumerate(zip(data, texts)):
            target = " ".join(text.split())
            targets.setdefault(target, {"text": target, "language": "zh"})
            writer.add(
                signal,
                {
                    "sample_id": f"{recording}/trial-{i:03d}",
                    "subject": subject,
                    "recording_id": recording,
                    "target_id": target,
                    "valid_length": signal.shape[-1],
                    "split": "unassigned",
                },
            )
        print(f"AUTHOR_IMPORT {index}/{len(files)} {path.name} samples={len(records)}", flush=True)
    groups = sorted(targets)
    train, test = train_test_split(
        groups, test_size=cfg["data"]["test_fraction"], random_state=cfg["data"]["split_seed"]
    )
    train, val = train_test_split(
        train,
        test_size=cfg["data"]["validation_fraction"] / (1 - cfg["data"]["test_fraction"]),
        random_state=cfg["data"]["split_seed"],
    )
    assign = {x: "train" for x in train} | {x: "val" for x in val} | {x: "test" for x in test}
    for row in writer.rows:
        row["split"] = assign[row["target_id"]]
    writer.finish(
        {
            "dataset": cfg["dataset_id"],
            "modality": "text",
            "frequency": 500.0,
            "preprocessing": "released_author_imagined_epochs_no_refilter_no_refit",
            "import_config": cfg,
            "split_policy": "stimulus_disjoint",
            "excluded_exact_duplicate_files": duplicates,
            "input_protocol": "neuralbench_amplitude_v1",
            "eeg_unit": "V",
            "recording_normalizers": normalizers,
            "normalizer_scope": "author_retained_epochs_concatenated_per_recording",
            **canonical,
        },
        targets,
        {
            "phase": "imagined",
            "source": "author_released_pkl",
            "additional_filter": None,
            "duplicate_policy": "keep_first_byte_identical_file",
            "excluded_duplicates": duplicates,
        },
    )
    return {
        "cache": str(destination),
        "samples": len(writer.rows),
        "targets": len(targets),
        "duplicates": len(duplicates),
    }
