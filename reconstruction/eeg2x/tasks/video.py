#!/usr/bin/env python
"""Task interface for ``video_generation``.

``sample_id`` is ``"<h5 file stem>_clip-<row:04d>"``, derived by
:meth:`VideoSample.from_h5_row` from the same inputs as the evaluator.

Prediction format
-----------------
A model returns one dict per sample::

    {"path": "<file>.npy#<row>"}          # one generated clip, or
    {"path": "<file>.npy", ...}           # the whole stacked array (row picked by sample_id)
    {"data_ref": "h5://<file>#<dataset>[<row>]"}

``path`` is the key declared by ``TASK_REGISTRY["video_generation"]["pred_required"]``
and validated before scoring.

Ground truth
------------
The ground-truth clip lives inside the test HDF5 as ``gt_frames``; the evaluator
hands the metrics an ``h5://<file>#gt_frames[<row>]`` reference, which
``metrics/video_generation.py`` resolves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


TASK_ID = "video_generation"
DATASET_ID = "seed_dv"


EPOCH_TYPE = "video_clip"

N_FRAMES = 6
FRAME_HEIGHT = 288
FRAME_WIDTH = 512

GT_TOP_K = 3


def make_sample_id(h5_stem: str, row: int) -> str:
    """Return ``"<h5_stem>_clip-<row:04d>"`` for a clip row."""

    return f"{h5_stem}_clip-{row:04d}"


@dataclass
class VideoSample:
    """One EEG epoch plus the identity of the clip it was recorded against."""

    sample_id: str
    subject_id: str
    split: str
    eeg: np.ndarray
    channel_names: List[str]
    concept: Optional[int] = None
    caption: str = ""
    stimulus_id: str = ""
    stimulus_uri: str = ""
    stimulus_transform: Dict[str, Any] = field(default_factory=dict)
    gt_ref: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_h5_row(cls, h5: Any, row: int, *, h5_path: str | Path) -> "VideoSample":
        """Build a sample from one row of a loader-written HDF5.

        Row order matches the stimulus manifest written alongside the file.
        """

        import json

        n_epochs = int(h5.attrs["n_epochs"])
        if not 0 <= row < n_epochs:
            raise IndexError(f"row {row} outside the {n_epochs} epochs of {h5_path}")
        for name in ("stimulus_id", "stimulus_uri", "stimulus_transform_json"):
            if name not in h5:
                raise KeyError(
                    f"{h5_path} has no stimulus manifest column {name!r}; "
                    "the file was not written by the v2 loader"
                )

        def _text(name: str, default: str = "") -> str:
            if name not in h5:
                return default
            value = h5[name][row]
            return value.decode("utf-8") if isinstance(value, bytes) else str(value)

        stem = Path(h5_path).stem
        eeg_field = "data" if "data" in h5 else "eeg"
        gt_ref = (
            f"h5://{Path(h5_path).resolve()}#gt_frames[{row}]"
            if "gt_frames" in h5 else ""
        )
        return cls(
            sample_id=make_sample_id(stem, row),
            subject_id=str(h5.attrs["subject_id"]),
            split=str(h5.attrs["split"]),
            eeg=np.asarray(h5[eeg_field][row], dtype=np.float32),
            channel_names=[
                c.decode("utf-8") if isinstance(c, bytes) else str(c)
                for c in h5["channel_names"][:]
            ],
            concept=int(h5["event_concept"][row]) if "event_concept" in h5 else None,
            caption=_text("event_caption"),
            stimulus_id=_text("stimulus_id"),
            stimulus_uri=_text("stimulus_uri"),
            stimulus_transform=json.loads(
                _text("stimulus_transform_json") or "{}"),
            gt_ref=gt_ref,
            meta={
                "dataset": str(h5.attrs["dataset_id"]),
                "subject": str(h5.attrs["subject_id"]),
                "split": str(h5.attrs["split"]),
            },
        )

    @property
    def n_channels(self) -> int:
        return int(self.eeg.shape[0])

    @property
    def n_samples(self) -> int:
        return int(self.eeg.shape[1])


@dataclass
class VideoGenerationOutput:
    """One generated clip, in the format ``benchmark_eval`` expects."""

    sample_id: str
    path: str = ""
    data_ref: str = ""
    query_embedding: Optional[List[float]] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_prediction(self) -> Dict[str, Any]:
        pred: Dict[str, Any] = {"sample_id": self.sample_id}
        if self.path:
            pred["path"] = self.path
        if self.data_ref:
            pred["data_ref"] = self.data_ref
        if self.query_embedding is not None:
            pred["query_embedding"] = self.query_embedding
        pred.update(self.meta)
        return pred


def validate_video_output(value: Any) -> Dict[str, Any]:
    """Return the prediction dict, or raise on a malformed prediction."""

    if not isinstance(value, dict):
        raise TypeError(
            f"video_generation prediction must be a dict, got {type(value).__name__}"
        )
    if "path" not in value and "data_ref" not in value:
        raise KeyError(
            "video_generation prediction needs 'path' or 'data_ref' "
            f"(got keys: {sorted(value)})"
        )
    for key in ("path", "data_ref"):
        if key in value and not isinstance(value[key], str):
            raise TypeError(f"prediction['{key}'] must be a string")
    return value


def load_video_schema_registry() -> Dict[str, Any]:
    """Expose the task's registry entry for tests and tooling."""

    from core.registry import get_task_config

    return get_task_config(TASK_ID)
