"""Training entry point for the ENIGMA baseline."""
from __future__ import annotations

import logging
from pathlib import Path

from eeg2x import sources
from eeg2x.datasets import DatasetSpec
from eeg2x.paths import artifact_dir, h5_dir

from .pipeline import EPOCHS, BATCH_SIZE, run_enigma
from .runner import _h5_owner

log = logging.getLogger("eeg2x.baselines.enigma.train_v8")


def run_training(dataset: DatasetSpec, subject: str, *, device: str = "cuda:0",
                 epochs: int = EPOCHS, batch_size: int = BATCH_SIZE,
                 overwrite: bool = False) -> Path:
    output = artifact_dir(dataset.name, "enigma", subject, layout="v3")
    feature_store = output / "features" / sources.v2("clip_features")
    run_enigma(
        dataset=dataset.name, subject=subject,
        profile_id=dataset.profile_for("enigma_cnn"),
        h5_dir=h5_dir(dataset.name, _h5_owner(), subject),
        artifact_root=output, feature_store=feature_store,
        device=device, seed=2000, overwrite=bool(overwrite),
        epochs=int(epochs), batch_size=int(batch_size))
    checkpoint = output / sources.baseline_checkpoint("enigma", "final")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"ENIGMA produced no checkpoint at {checkpoint}")
    log.info("trained ENIGMA -> %s", checkpoint)
    return checkpoint


__all__ = ["run_training"]
