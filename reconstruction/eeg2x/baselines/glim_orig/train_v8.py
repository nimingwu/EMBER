"""Training entry for the GLIM Orig. baseline (shared GLIM trainer)."""
from __future__ import annotations

from pathlib import Path

from eeg2x.datasets import DatasetSpec
from eeg2x.frameworks.glim.pipeline import (
    resolve_paths, run_training as _run_training,
)


def run_training(dataset: DatasetSpec, *, epochs: int = 200,
                 batch_size: int | None = None,
                 devices: int = 1, num_workers: int = 2,
                 limit_train_batches: int | None = None,
                 limit_val_batches: int | None = None,
                 early_stop_patience: int = 15,
                 overwrite: bool = False) -> Path:
    paths = resolve_paths(dataset, "glim_orig")
    return _run_training(
        paths, epochs=int(epochs), batch_size=batch_size,
        devices=int(devices), num_workers=int(num_workers),
        limit_train_batches=limit_train_batches,
        limit_val_batches=limit_val_batches,
        early_stop_patience=int(early_stop_patience),
        overwrite=bool(overwrite))


__all__ = ["run_training"]
