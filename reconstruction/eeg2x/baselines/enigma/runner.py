"""Inference entry point for the ENIGMA baseline."""
from __future__ import annotations

import logging
import shutil
from pathlib import Path

from eeg2x import encoders as encoder_registry
from eeg2x import sources
from eeg2x.datasets import DatasetSpec
from eeg2x.paths import artifact_dir, h5_dir

from .pipeline import run_enigma

log = logging.getLogger("eeg2x.baselines.enigma")


def run_inference(dataset: DatasetSpec, subject: str, *,
                  device: str = "cuda:0",
                  overwrite_outputs: bool = False,
                  noise: str = "none", noise_seed: int = 2000,
                  distinct_images: int | None = None) -> Path:
    """Re-run the ENIGMA inference chain from a trained checkpoint and evaluate it.

    With ``noise="gaussian"`` the checkpoint is read from the clean root
    directory and artifacts are written to ``<clean root>/noise_control/`` (see
    :mod:`eeg2x.noise_control`).
    """
    source = artifact_dir(dataset.name, "enigma", subject)
    output = artifact_dir(dataset.name, "enigma", subject, layout="v3")
    trained_checkpoint = output / sources.baseline_checkpoint("enigma", "final")
    trained_store = output / "features" / sources.v2("clip_features")
    if trained_checkpoint.is_file():
        checkpoint = trained_checkpoint
        feature_store = trained_store
    else:
        checkpoint = source / sources.baseline_checkpoint("enigma", "final")
        feature_store = source / "features" / sources.v2("clip_features")
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"no trained ENIGMA checkpoint at {checkpoint}; run "
            "`--stages train` to create one")
    if not feature_store.is_file():
        raise FileNotFoundError(f"missing CLIP feature store: {feature_store}")


    if overwrite_outputs and output.is_dir():
        for child in output.iterdir():
            if child.name == "model":
                continue
            shutil.rmtree(child) if child.is_dir() else child.unlink()

    staged = output / sources.baseline_checkpoint("enigma", "final")
    staged.parent.mkdir(parents=True, exist_ok=True)
    if not staged.is_file():
        shutil.copy2(checkpoint, staged)
        log.info("staged v2 checkpoint -> %s", staged)

    return run_enigma(
        dataset=dataset.name, subject=subject,
        profile_id=dataset.profile_for("enigma_cnn"),

        h5_dir=h5_dir(dataset.name, _h5_owner(), subject),
        artifact_root=output,
        feature_store=feature_store,
        device=device, seed=2000,
        overwrite=False,
        noise=noise, noise_seed=noise_seed,
        distinct_images=distinct_images,
    )


def _h5_owner() -> str:
    spec = encoder_registry.resolve("enigma_cnn")
    return spec.h5_encoder or spec.name


__all__ = ["run_inference"]
