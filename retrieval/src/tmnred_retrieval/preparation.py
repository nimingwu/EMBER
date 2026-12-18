"""Import author-preprocessed TMNRED .set with author evt.bdf and Block sheets."""

from __future__ import annotations
import tempfile
from collections import Counter
from pathlib import Path
import numpy as np
from eegbench.input_processing import recording_statistics
from eegbench.preprocessing import CacheWriter, channel_metadata
from eegbench.splits import canonical_text, split_groups, text_id

STIMULUS_CODES = set(range(15, 65))


def _source_sentences(path: Path) -> dict[tuple[int, int], str]:
    """Use the author's eight Block sheets; event codes restart at 15 in each."""
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    if set(workbook.sheetnames) != {f"Block{i}" for i in range(1, 9)}:
        raise ValueError(f"Expected exactly Block1..Block8 in {path}")
    result = {}
    for session in range(1, 9):
        rows = workbook[f"Block{session}"].iter_rows(values_only=True)
        header = list(next(rows))
        if not {"Labels", "Material statement"}.issubset(header):
            raise ValueError(f"Missing source columns in Block{session}: {path}")
        code_col, text_col = (header.index("Labels"), header.index("Material statement"))
        for row in rows:
            code = int(row[code_col])
            key = (session, code)
            if key in result:
                raise ValueError(f"Duplicate source label {key}: {path}")
            result[key] = canonical_text(str(row[text_col]))
        if {code for block, code in result if block == session} != STIMULUS_CODES:
            raise ValueError(f"Block{session} source labels are not 15..64")
        if len({text for (block, _), text in result.items() if block == session}) != 50:
            raise ValueError(f"Block{session} has repeated source sentences")
    if len(result) != 400:
        raise ValueError(f"Expected 400 Block/code mappings: {path}")
    return result


def _event_files(root: Path) -> list[Path]:
    files = sorted(root.glob("sub-*/ses-*/eeg/*_events.tsv"))
    if not files:
        raise FileNotFoundError(f"No TMNRED BIDS events under {root}")
    return files


def _inventory(cfg: dict) -> tuple[list[Path], list[dict]]:
    root = Path(cfg["dataset_root"])
    _source_sentences(Path(cfg["data"]["source_material"]))
    files = _event_files(root)
    if len(files) != 240:
        raise ValueError(f"Expected 240 BIDS sessions, got {len(files)}")
    excluded = cfg["data"].get("excluded_sessions", {})
    included, skipped, seen = ([], [], set())
    for file in files:
        subject, session = (file.parent.parent.parent.name, file.parent.parent.name)
        recording = f"{subject}/{session}"
        if recording in seen:
            raise ValueError(f"Duplicate session: {recording}")
        seen.add(recording)
        source = root / "derivatives" / "preproc" / subject / session / f"{subject}-{session}.set"
        author_events = source.parent / "evt.bdf"
        if recording in excluded:
            if not excluded[recording]:
                raise ValueError(f"Missing exclusion reason: {recording}")
            if source.is_file():
                raise ValueError(f"Author .set is now present; revisit exclusion: {recording}")
            skipped.append(
                {
                    "recording": recording,
                    "reason": excluded[recording],
                    "author_set_exists": source.is_file(),
                }
            )
        elif not source.is_file() or not author_events.is_file():
            raise FileNotFoundError(f"Author .set and evt.bdf required for {recording}: {source}")
        else:
            included.append(source)
    if set(excluded) - seen:
        raise ValueError(f"Excluded session absent from release: {set(excluded) - seen}")
    return (included, skipped)


def _author_events(raw, evt_file: Path, source: Path) -> np.ndarray:
    """Validate the author's processed annotations against its original evt.bdf."""
    import mne

    processed = [
        (float(a["onset"]), str(a["description"]).strip())
        for a in raw.annotations
        if str(a["description"]).strip().isdigit()
    ]
    original = [
        (float(a["onset"]), str(a["description"]).strip()) for a in mne.read_annotations(evt_file)
    ]
    codes = [int(label) for _, label in processed]
    if (
        not processed
        or len(processed) > 50
        or len(set(codes)) != len(codes)
        or set(codes) - STIMULUS_CODES
    ):
        raise ValueError(f"Author .set has invalid or repeated Block stimulus codes: {source}")
    if len(original) != len(processed) or [label for _, label in original] != [
        label for _, label in processed
    ]:
        raise ValueError(f"Author .set codes disagree with evt.bdf: {source}")
    offsets = np.asarray([before - after for (before, _), (after, _) in zip(original, processed)])
    if np.max(np.abs(offsets - np.median(offsets))) > 2 / raw.info["sfreq"]:
        raise ValueError(f"Author evt.bdf/.set timing differs beyond two samples: {source}")
    events, _ = mne.events_from_annotations(
        raw, event_id={str(code): code for code in STIMULUS_CODES}, use_rounding=True, verbose=False
    )
    if events[:, 2].tolist() != codes:
        raise ValueError(f"MNE event conversion changed author code order: {source}")
    return events


def _import(
    cfg: dict,
    files: list[Path],
    skipped: list[dict],
    destination: Path,
    mapping: dict[tuple[int, int], str],
) -> dict:
    import mne

    root = Path(cfg["dataset_root"])
    writer = CacheWriter(destination)
    targets, normalizers, source_files = ({}, {}, [])
    dropped = Counter()
    canonical = None
    if float(cfg["data"]["epoch_seconds"]) != 2.0:
        raise ValueError("TMNRED reading interval is 0–2 seconds")
    for index, source in enumerate(files, 1):
        subject = source.parent.parent.name
        session = source.parent.name
        session_index = int(session.removeprefix("ses-"))
        evt_file = source.parent / "evt.bdf"
        event_file = (
            root
            / subject
            / session
            / "eeg"
            / f"{subject}_{session}_task-fuzzysemanticrecognition_events.tsv"
        )
        raw = mne.io.read_raw_eeglab(source, preload=True, verbose=False)
        if not np.isclose(raw.info["sfreq"], 200):
            raise ValueError(f"Expected author-preprocessed 200 Hz EEG: {source}")
        mne_events = _author_events(raw, evt_file, source)
        picks = mne.pick_types(raw.info, eeg=True, eog=False, stim=False, exclude=[])
        names = [raw.ch_names[p] for p in picks]
        if len(names) != 30:
            raise ValueError(f"Expected 30 scalp EEG channels: {source}")
        positions = np.asarray([raw.info["chs"][p]["loc"][:3] for p in picks])
        if np.isfinite(positions).all() and np.all(np.linalg.norm(positions, axis=1) > 0):
            layout = {
                "channel_names": names,
                "channel_positions": positions.tolist(),
                "position_unit": "m",
                "coordinate_frame": "head",
                "valid_channels": 30,
                "coordinate_source": "released_EEGLAB_chanlocs",
            }
        else:
            layout = channel_metadata(names, "standard_1020")
            layout["coordinate_source"] = "standard_1020_fallback_for_missing_EEGLAB_chanlocs"
        if canonical is None:
            canonical = layout
        elif (
            names != canonical["channel_names"]
            or layout["coordinate_source"] != canonical["coordinate_source"]
            or (
                not np.allclose(
                    layout["channel_positions"], canonical["channel_positions"], atol=1e-06
                )
            )
        ):
            raise ValueError(f"Channel order/geometry differs: {source}")
        recording = f"{subject}/{session}"
        normalizers[recording] = recording_statistics(
            raw.get_data(picks=picks), baseline_corrected=False
        )
        epochs = mne.Epochs(
            raw,
            mne_events,
            event_id=None,
            tmin=0,
            tmax=2 - 1 / 200,
            baseline=None,
            picks=picks,
            preload=True,
            reject_by_annotation=True,
            verbose=False,
        )
        dropped.update((reason for reasons in epochs.drop_log for reason in reasons))
        for trial_index, signal in zip(epochs.selection, epochs.get_data(copy=False)):
            code = int(mne_events[trial_index, 2])
            sentence = mapping[session_index, code]
            uid = text_id(sentence)
            targets[uid] = {"text": sentence, "language": "zh"}
            writer.add(
                signal,
                {
                    "sample_id": f"{recording}/trial-{trial_index:02d}",
                    "subject": subject,
                    "session": session,
                    "recording_id": recording,
                    "event_code": code,
                    "target_id": uid,
                    "valid_length": signal.shape[-1],
                    "split": "unassigned",
                },
            )
        fdt = source.with_suffix(".fdt")
        source_files.append(
            {
                "set": str(source),
                "fdt": str(fdt) if fdt.is_file() else None,
                "author_evt": str(evt_file),
                "bids_events_reference_only": str(event_file),
            }
        )
        print(f"Imported {index}/{len(files)} {subject}/{session}", flush=True)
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
            "modality": "text",
            "frequency": 200,
            "preprocessing": "TMNRED_author_Preprocess.m_set_evt.bdf_0.5-80Hz_50Hz_notch_no_refilter",
            "source_config": cfg["data"],
            "input_protocol": "neuralbench_amplitude_v1",
            "eeg_unit": "V",
            "recording_normalizers": normalizers,
            "split_policy": "stimulus_disjoint",
            **canonical,
        },
        targets,
        {
            "phase": "reading_0_to_2s",
            "additional_bandpass": None,
            "excluded_sessions": skipped,
            "dropped": dict(dropped),
            "target_policy": "NFC_whitespace_original_sentence",
        },
    )
    return {
        "cache": str(destination),
        "samples": len(writer.rows),
        "targets": len(targets),
        "dropped": dict(dropped),
        "excluded_sessions": skipped,
    }


def prepare(cfg: dict) -> dict:
    files, skipped = _inventory(cfg)
    mapping = _source_sentences(Path(cfg["data"]["source_material"]))
    root = Path(cfg["cache_root"]) / cfg["dataset_id"]
    if root.exists():
        raise FileExistsError(f"Cache exists: {root}; use a new cache_root for a new preparation")
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tmnred-stage-", dir=root.parent) as temp:
        result = _import(cfg, files, skipped, Path(temp) / "cache", mapping)
        (Path(temp) / "cache").rename(root)
        result["cache"] = str(root)
        return result
