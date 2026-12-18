"""Join COFETT phase markers to the original sentence sheets and cache EEG."""

from __future__ import annotations
import csv
import tempfile
from collections import Counter
from pathlib import Path
import mne
import numpy as np
from eegbench.input_processing import recording_statistics
from eegbench.io import read_json
from eegbench.preprocessing import CacheWriter
from eegbench.splits import canonical_text, split_groups, text_id

PHASE_CODES = (65329, 65379, 65381)
SENTENCE_COLUMN = "\u53e5\u5b50"


def sentences(path: Path) -> list[str]:
    from openpyxl import load_workbook

    sheet = load_workbook(path, read_only=True, data_only=True).active
    rows = sheet.iter_rows(values_only=True)
    header = list(next(rows))
    if SENTENCE_COLUMN not in header:
        raise ValueError(f"Expected the author sentence column: {path}")
    index = header.index(SENTENCE_COLUMN)
    result = [canonical_text(str(row[index])) for row in rows if row[index] is not None]
    if not result:
        raise ValueError(f"No sentences: {path}")
    return result


def trials(path: Path, expected_count: int) -> list[tuple[float, float]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    phase = [
        (int(row["value"]), float(row["onset"])) for row in rows if int(row["value"]) in PHASE_CODES
    ]
    if len(phase) != 3 * expected_count:
        raise ValueError(
            f"Phase/stimulus count differs in {path}: {len(phase)} vs {3 * expected_count}"
        )
    result = []
    for index in range(0, len(phase), 3):
        triplet = phase[index : index + 3]
        if tuple((code for code, _ in triplet)) != PHASE_CODES:
            raise ValueError(f"Invalid reading/recall/rest order in {path} at trial {index // 3}")
        reading, recall, rest = (onset for _, onset in triplet)
        if not reading < recall < rest:
            raise ValueError(f"Non-increasing trial times in {path}")
        result.append((recall, rest))
    return result


def _sheet_for_run(author_root: Path, raw_file: Path) -> Path:
    import re

    match = re.search("_task-para([12])_run-(\\d+)_eeg\\.edf$", raw_file.name)
    if not match:
        raise ValueError(f"Unexpected COFETT BIDS filename: {raw_file.name}")
    task, run = (int(match.group(1)), int(match.group(2)))
    if run not in (1, 2, 3, 4):
        raise ValueError(f"Unexpected run {run}")
    name = f"text1-{run}.xlsx" if task == 1 else "text2.xlsx"
    return author_root / "psychopy" / name


def _import(cfg: dict, files: list[Path], destination: Path) -> dict:
    source = Path(cfg["dataset_root"])
    cleaned_root = Path(cfg["data"]["preprocessed_root"])
    author = Path(cfg["author_code_root"])
    writer = CacheWriter(destination)
    targets, normalizers = ({}, {})
    dropped = Counter()
    canonical = None
    frequency = None
    maximum = float(cfg["data"]["max_epoch_seconds"])
    for index, raw_file in enumerate(files, 1):
        relative = raw_file.relative_to(source)
        cleaned_file = (
            cleaned_root / relative.parent / relative.name.replace("_eeg.edf", "_preproc_raw.fif")
        )
        if not cleaned_file.is_file():
            raise FileNotFoundError(f"Run `preprocess` or provide the cleaned FIF: {cleaned_file}")
        sheet = _sheet_for_run(author, raw_file)
        text = sentences(sheet)
        events_file = raw_file.with_name(raw_file.name.replace("_eeg.edf", "_events.tsv"))
        intervals = trials(events_file, len(text))
        raw = mne.io.read_raw_fif(cleaned_file, preload=True, verbose=False)
        if not np.isclose(raw.info["sfreq"], 500):
            raise ValueError(f"Expected paper's 500 Hz cleaned EEG: {cleaned_file}")
        picks = mne.pick_types(raw.info, eeg=True, eog=False, stim=False, exclude=[])
        names = [raw.ch_names[p] for p in picks]
        positions = np.asarray([raw.info["chs"][p]["loc"][:3] for p in picks])
        if (
            len(names) != 122
            or not np.isfinite(positions).all()
            or np.any(np.linalg.norm(positions, axis=1) == 0)
        ):
            raise ValueError(f"Invalid COFETT electrode geometry: {cleaned_file}")
        layout = {
            "channel_names": names,
            "channel_positions": positions.tolist(),
            "position_unit": "m",
            "coordinate_frame": "head",
            "valid_channels": len(names),
        }
        if canonical is None:
            canonical, frequency = (layout, raw.info["sfreq"])
        elif names != canonical["channel_names"] or not np.allclose(
            positions, canonical["channel_positions"], atol=1e-06
        ):
            raise ValueError(f"Channel layout varies: {cleaned_file}")
        recording = str(relative.parent / raw_file.stem)
        normalizers[recording] = recording_statistics(
            raw.get_data(picks=picks), baseline_corrected=False
        )
        report_file = cleaned_file.with_suffix(".json")
        report = read_json(report_file)
        if (
            report["trial_count"] != len(intervals)
            or report["autoreject_phase"] != "recall_first_common_2s_before_ICA"
        ):
            raise ValueError(f"Preprocessing trial rejection settings differ: {report_file}")
        bad_trials = set(report["autoreject_bad_trials"])
        total = round(maximum * frequency)
        for trial_index, ((start, stop), sentence) in enumerate(zip(intervals, text)):
            if trial_index in bad_trials:
                dropped["autoreject_first_2s"] += 1
                continue
            duration = stop - start
            if duration > maximum:
                raise ValueError(
                    f"Increase max_epoch_seconds; trial {trial_index} lasts {duration:.3f}s"
                )
            a, b = (round(start * frequency), round(stop * frequency))
            if a < 0 or b > raw.n_times or a >= b:
                dropped["outside_recording"] += 1
                continue
            if any(
                (
                    annotation["description"].startswith("BAD")
                    and annotation["onset"] < stop
                    and (annotation["onset"] + annotation["duration"] > start)
                    for annotation in raw.annotations
                )
            ):
                dropped["author_bad_annotation"] += 1
                continue
            signal = raw.get_data(picks=picks, start=a, stop=b)
            if not np.isfinite(signal).all():
                dropped["nonfinite"] += 1
                continue
            length = signal.shape[-1]
            if length > total:
                raise ValueError("Rounded trial exceeds configured maximum")
            padded = np.zeros((len(picks), total), dtype=np.float32)
            padded[:, :length] = signal
            uid = text_id(sentence)
            targets[uid] = {"text": sentence, "language": "zh"}
            writer.add(
                padded,
                {
                    "sample_id": f"{recording}/trial-{trial_index:03d}",
                    "subject": relative.parts[0],
                    "session": relative.parts[1],
                    "recording_id": recording,
                    "target_id": uid,
                    "valid_length": length,
                    "split": "unassigned",
                },
            )
        print(f"Imported {index}/{len(files)} {raw_file.name}", flush=True)
    if len(targets) < 3:
        raise ValueError("Too few distinct sentence targets")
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
            "frequency": frequency,
            "preprocessing": "COFETT_paper_described_cleaned_FIF_no_extra_bandpass",
            "source_config": cfg["data"],
            "input_protocol": "neuralbench_amplitude_v1",
            "eeg_unit": "V",
            "recording_normalizers": normalizers,
            "split_policy": "stimulus_disjoint",
            **canonical,
        },
        targets,
        {
            "phase": "inner_speech_recall_to_rest",
            "additional_bandpass": None,
            "dropped": dict(dropped),
            "target_policy": "NFC_whitespace_original_sentence",
        },
    )
    return {
        "samples": len(writer.rows),
        "targets": len(targets),
        "dropped": dict(dropped),
        "cache": str(destination),
    }


def prepare(cfg: dict) -> dict:
    files = sorted(Path(cfg["dataset_root"]).glob("sub-*/ses-*/eeg/*_eeg.edf"))
    if not files:
        raise FileNotFoundError(f"No COFETT BIDS EDF files under {cfg['dataset_root']}")
    root = Path(cfg["cache_root"]) / cfg["dataset_id"]
    if root.exists():
        raise FileExistsError(f"Cache exists: {root}; use a new cache_root for a new preparation")
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cofett-stage-", dir=root.parent) as temp:
        result = _import(cfg, files, Path(temp) / "cache")
        (Path(temp) / "cache").rename(root)
        result["cache"] = str(root)
        return result
