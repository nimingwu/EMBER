"""Training entry point for the EEGVid (Orig.) baseline."""
from __future__ import annotations

from pathlib import Path

from eeg2x.datasets import DatasetSpec
from eeg2x.paths import video_dataset_id, video_h5_dir

from .model import EEGVidModel
from .runner import output_dir


def run_training(dataset: DatasetSpec, subject: str, *,
                 overwrite: bool = False, device: str = "cuda") -> Path:
    track = output_dir(dataset.name, subject)
    track.mkdir(parents=True, exist_ok=True)
    h5_subject = subject
    model = EEGVidModel({
        "subject_id": h5_subject,
        "h5_dir": str(video_h5_dir(dataset.name, "eegvid_nice")),
        "dataset_id": video_dataset_id(dataset.name),
        "work_dir": str(track),
        "device": device,
    })
    model.train({"force": bool(overwrite), "device": device})
    return track / "checkpoints"


__all__ = ["run_training"]
