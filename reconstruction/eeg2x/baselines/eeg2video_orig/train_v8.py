"""Training entry point for the EEG2Video (Orig.) baseline."""
from __future__ import annotations

from pathlib import Path

from eeg2x.datasets import DatasetSpec
from eeg2x.paths import video_h5_dir

from .model import EEG2VideoPaperModel
from .runner import output_dir


def run_training(dataset: DatasetSpec, subject: str, *,
                 overwrite: bool = False) -> Path:
    track = output_dir(dataset.name, subject)
    track.mkdir(parents=True, exist_ok=True)
    model = EEG2VideoPaperModel({
        "subject_id": subject,
        "dataset_id": dataset.name,
        "h5_dir": str(video_h5_dir(dataset.name, "eegnet")),
        "work_dir": str(track),
    })
    model.train({"force": bool(overwrite)})
    return track / "checkpoints"


__all__ = ["run_training"]
