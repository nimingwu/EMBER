"""Training entry point for the AVDE baseline."""
from __future__ import annotations

import logging
from pathlib import Path

from eeg2x import sources
from eeg2x.datasets import DatasetSpec
from eeg2x.paths import artifact_dir, h5_dir

from .pipeline import run_avde

log = logging.getLogger("eeg2x.baselines.avde.train_v8")


def run_training(dataset: DatasetSpec, subject: str, *, device: str = "cuda:0",
                 overwrite: bool = False,
                 stage1_epochs: int = 50,
                 stage2_epochs: int = 30) -> Path:
    output = artifact_dir(dataset.name, "avde", subject, layout="v3")
    feature_store = output / "features" / sources.v2("clip_features")
    run_avde(
        dataset=dataset.name, subject=subject,
        profile_id=dataset.profile_for("labram"),
        h5_dir=h5_dir(dataset.name, "labram", subject),
        artifact_root=output, feature_store=feature_store,
        device=device, seed=2000, overwrite=bool(overwrite),
        stage1_epochs=int(stage1_epochs), stage2_epochs=int(stage2_epochs))
    checkpoint = output / sources.avde_checkpoint("stage2_best")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"AVDE produced no checkpoint at {checkpoint}")
    log.info("trained AVDE -> %s", checkpoint)
    return checkpoint


__all__ = ["run_training"]
