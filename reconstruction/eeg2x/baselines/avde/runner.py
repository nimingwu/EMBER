"""Inference entry point for the AVDE baseline.

AVDE is a two-stage autoregressive method: stage 1 does contrastive fine-tuning
with LaBraM and stage 2 trains a VAR. Both stages reuse existing checkpoints:

    stage1: train unless checkpoint-best.pth or checkpoint-final.pth exists
    stage2: train unless ar-ckpt-best.pth exists

The encoder is LaBraM, so this entry point reads the LaBraM HDF5 branch with its
preprocessing profile.
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path

from eeg2x import sources
from eeg2x.datasets import DatasetSpec
from eeg2x.paths import artifact_dir, h5_dir

from .pipeline import run_avde

log = logging.getLogger("eeg2x.baselines.avde")


CHECKPOINTS = tuple(
    sources.avde_checkpoint(key)
    for key in ("stage1_best", "stage1_final", "stage2_best", "stage2_last")
)


def run_inference(dataset: DatasetSpec, subject: str, *,
                  device: str = "cuda:0",
                  overwrite_outputs: bool = False,
                  noise: str = "none", noise_seed: int = 2000,
                  distinct_images: int | None = None) -> Path:
    """Run the full AVDE inference chain from trained checkpoints and evaluate it.

    With ``noise="gaussian"`` the checkpoints are read from the clean root
    directory and only the test-set EEG is replaced; generated and evaluation
    artifacts are written to ``<clean root>/noise_control/``.
    """
    source = artifact_dir(dataset.name, "avde", subject)
    output = artifact_dir(dataset.name, "avde", subject, layout="v3")
    trained_store = output / "features" / sources.v2("clip_features")
    source_store = source / "features" / sources.v2("clip_features")
    if trained_store.is_file():
        feature_store = trained_store
    else:
        feature_store = source_store
    if not feature_store.is_file():
        raise FileNotFoundError(f"missing CLIP feature store: {feature_store}")

    if (output / sources.avde_checkpoint("stage2_best")).is_file():
        log.info("using trained AVDE checkpoints under %s", output)
    else:
        staged = 0
        for relative in CHECKPOINTS:
            src = source / relative
            if not src.is_file():
                continue
            dst = output / relative
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.is_file():
                shutil.copy2(src, dst)
                staged += 1
        if not (output / sources.avde_checkpoint("stage2_best")).is_file():
            raise FileNotFoundError(
                f"no trained AVDE checkpoint under {source}; run "
                "`--stages train` to create one")
        log.info("staged %d v2 checkpoint(s) -> %s", staged, output)

    if overwrite_outputs and output.is_dir():
        for child in output.iterdir():
            if child.name in ("stage1", "stage2"):
                continue
            shutil.rmtree(child) if child.is_dir() else child.unlink()

    return run_avde(
        dataset=dataset.name, subject=subject,

        profile_id=dataset.profile_for("labram"),
        h5_dir=h5_dir(dataset.name, "labram", subject),
        artifact_root=output,
        feature_store=feature_store,
        device=device, seed=2000,
        overwrite=False,
        noise=noise, noise_seed=noise_seed,
        distinct_images=distinct_images,
    )


__all__ = ["CHECKPOINTS", "run_inference"]
