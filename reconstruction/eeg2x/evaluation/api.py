"""Evaluation entry point: validate benchmark HDF5 files, score predictions, and
write the report.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Sequence

from eeg2x.data import write_json
from eeg2x.rawdata import require_benchmark_output

from .evaluator import (
    discover_h5_files, extract_ground_truths, generate_report, print_report,
)
from .registry import get_task_config
from eeg2x.h5_schema import validate_h5_file


_IMAGE_TASKS = ("image_retrieval", "image_generation", "concept_classification")


def evaluate_predictions(*, task: str, h5_dir: str | Path,
                         predictions_path: str | Path,
                         output_path: str | Path,
                         metrics: Sequence[str] | None = None) -> Path:
    """Validate the benchmark HDF5 files, score predictions, and write the report."""
    h5_root = require_benchmark_output(h5_dir)
    prediction_file = require_benchmark_output(predictions_path)
    output = require_benchmark_output(output_path)
    h5_files = discover_h5_files(str(h5_root), task)
    if not h5_files:
        raise ValueError(f"No benchmark HDF5 files for {task} in {h5_root}")
    task_config = get_task_config(task)
    selected_metrics = (list(metrics) if metrics is not None
                        else list(task_config.get("default_metrics", ())))
    violations: List[str] = []
    for info in h5_files:
        ok, errors = validate_h5_file(info["path"], task_config["h5_schema"])
        if not ok:
            violations.append(f"{info['filename']}: {'; '.join(errors)}")
    if violations:
        raise ValueError("Benchmark HDF5 schema violations: " + " | ".join(violations))
    raw = json.loads(prediction_file.read_text(encoding="utf-8"))
    ground_truths, sample_meta = extract_ground_truths(h5_files, task)
    contract = _task_contract(task, h5_files, selected_metrics)
    report = generate_report(
        task=task, ground_truths=ground_truths,
        predictions=raw.get("predictions", raw), h5_files=h5_files,
        metric_names=selected_metrics,
        candidate_pool_ids=raw.get("candidate_pool_ids", []),
        candidate_embeddings=raw.get("candidate_embeddings"),
        sample_meta=sample_meta)
    if contract is not None:
        report["task_contract"] = contract
    print_report(report)
    return write_json(output, report)


def _task_contract(task: str, h5_files: List[dict],
                   metrics: Sequence[str]) -> dict | None:
    """Build the task contract record from ``eeg2x.tasks`` and the artifact HDF5.

    The contract holds the task declaration together with the EEG geometry read
    from the HDF5 (sampling rate, channel list, time window, preprocessing steps).
    """
    if task not in _IMAGE_TASKS:
        return None
    from eeg2x.tasks.image import TASK_REGISTRY, eeg_spec_from_h5_files

    spec = eeg_spec_from_h5_files([info["path"] for info in h5_files])
    task_spec = TASK_REGISTRY[task]
    return {
        "task": task,
        "task_id": task_spec.task_id,
        "output_type": task_spec.output_type,
        "metrics": list(metrics),
        "lower_is_better": list(task_spec.lower_is_better),
        "eeg": spec.to_dict(),
    }


__all__ = ["evaluate_predictions"]
