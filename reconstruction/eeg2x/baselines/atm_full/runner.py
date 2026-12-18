"""Entry point for the complete-ATM baseline.

One ATM-S encoder feeds three ordered branches: diffusion prior, low-level and
semantic.
"""
from __future__ import annotations

import logging
from pathlib import Path

from eeg2x import sources
from eeg2x.data import discover_subject_h5
from eeg2x.datasets import DatasetSpec
from eeg2x.paths import artifact_dir, h5_dir
from eeg2x.targets.clip import extract_features

from .pipeline import run_complete_atm
from .training import extract_atm_embeddings, train_atm

log = logging.getLogger("eeg2x.baselines.atm_full.runner")


def run_training(dataset: DatasetSpec, subject: str, *, device: str = "cuda:0",
                 epochs: int = 40, batch_size: int = 64,
                 overwrite: bool = False) -> Path:
    profile = dataset.profile_for("atm_s")
    h5 = h5_dir(dataset.name, "atm_s", subject)
    output = artifact_dir(dataset.name, "atm_full", subject, layout="v3")
    output.mkdir(parents=True, exist_ok=True)
    store = output / "features" / sources.v2("atm_full_features")
    train_h5 = discover_subject_h5(h5, subject, profile_id=profile, split="train")
    test_h5 = discover_subject_h5(h5, subject, profile_id=profile, split="test")
    extract_features(
        [*train_h5, *test_h5], store,
        kinds=("clip_vit_h", "vae_latent", "git_tokens"),
        batch_size=32, device=device, overwrite=overwrite, seed=2000)
    checkpoint = train_atm(
        subject_id=subject, h5_dir=h5, feature_store=store,
        output_dir=output / "atm_generation" / "model", mode="generation",
        epochs=int(epochs), batch_size=int(batch_size), learning_rate=3e-4,
        device=device, seed=2000, encoder="atm_s",
        encoder_config={"subject_id": subject}, profile_id=profile)
    embeddings = extract_atm_embeddings(
        subject_id=subject, h5_dir=h5, feature_store=store,
        checkpoint=checkpoint, output_dir=output / "embeddings",
        device=device, profile_id=profile)
    result = run_complete_atm(
        subject=subject, dataset=dataset.name, profile_id=profile,
        h5_dir=h5, artifact_root=output, feature_store=store,
        embeddings=embeddings, device=device, seed=2000,
        overwrite=overwrite, atm_epochs=int(epochs))
    log.info("complete ATM -> %s", result)
    return result


__all__ = ["run_training"]
