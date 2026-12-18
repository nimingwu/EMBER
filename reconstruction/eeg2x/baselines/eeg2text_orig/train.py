"""Training entry for the EEG-To-Text word-level-feature baseline.

The baseline trains from protocol HDF5 files plus side-car word-level feature
arrays, writes the checkpoint under the artifact tree, and
``runner.run_inference`` loads that checkpoint when it exists.

The optimizer is SGD with a step learning-rate schedule, and gradient
accumulation scales the effective optimizer batch. Hyperparameters are the
arguments of ``run_training``.
"""
from __future__ import annotations

import logging
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from eeg2x.data import write_json
from eeg2x import sources
from eeg2x.datasets import DatasetSpec
from eeg2x.paths import V2_TEXT_ROOT, V3_ROOT, require_v3_output
from eeg2x.protocol import SEED
from eeg2x.seeding import seed_everything

from .module.dataset import WordFeatureDataModule
from .module.model import EEGToTextModule
from .runner import TEXT_MODEL, _features_shape

log = logging.getLogger("eeg2x.baselines.eeg2text_orig.train")


def _paths(dataset: DatasetSpec) -> tuple[Path, Path, Path]:
    track = sources.eeg2text_run(dataset.name)
    if track.words is None:
        raise KeyError(f"EEG-To-Text track {dataset.name!r} has no word features")
    h5_dir = V2_TEXT_ROOT / track.h5
    word_features = V2_TEXT_ROOT / track.words
    output = require_v3_output(
        V3_ROOT / "artifacts" / dataset.name / "eeg2text_orig")
    if not h5_dir.is_dir():
        raise FileNotFoundError(f"missing EEG-To-Text HDF5 directory: {h5_dir}")
    if not word_features.is_file():
        raise FileNotFoundError(f"missing word-level features: {word_features}")
    return h5_dir, word_features, output


def run_training(
    dataset: DatasetSpec,
    *,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 5e-7,
    lr_step: int = 30,
    lr_gamma: float = 0.1,
    devices: int = 1,
    num_workers: int = 2,
    limit_train_batches: int | None = None,
    limit_val_batches: int | None = None,
    overwrite: bool = False,
    checkpoint: str | Path | None = None,
) -> Path:
    """Train EEG-To-Text and return ``<output>/checkpoints/last.ckpt``."""
    seed_everything(SEED)
    h5_dir, word_features, output = _paths(dataset)
    n_words, n_features = _features_shape(word_features)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoints" / "last.ckpt"

    if checkpoint_path.is_file() and not overwrite and checkpoint is None:
        log.info("reusing trained EEG-To-Text checkpoint: %s", checkpoint_path)
        return checkpoint_path

    n_devices = max(1, int(devices))
    accumulate = max(1, 576 // (int(batch_size) * n_devices))
    write_json(output / "train_config.json", {
        "model": "eeg2text_orig",
        "dataset": dataset.name,
        "mode": "train",
        "h5_dir": str(h5_dir),
        "word_features": str(word_features),
        "checkpoint": str(checkpoint) if checkpoint else None,
        "text_model": TEXT_MODEL,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "accumulate_grad_batches": accumulate,
        "devices": n_devices,
        "lr": float(lr),
        "lr_step": int(lr_step),
        "lr_gamma": float(lr_gamma),
        "seed": SEED,
    })

    dm = WordFeatureDataModule(
        str(h5_dir), str(word_features),
        bsz_train=int(batch_size), bsz_val=24, bsz_test=24,
        num_workers=int(num_workers))
    model = EEGToTextModule(
        text_model=TEXT_MODEL, max_len=n_words,
        lr=float(lr), lr_step=int(lr_step), lr_gamma=float(lr_gamma))
    callbacks = [
        ModelCheckpoint(
            dirpath=str(output / "checkpoints"), save_top_k=-1,
            every_n_epochs=10, save_last=True),
    ]
    trainer = L.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=n_devices,
        max_epochs=int(epochs),
        strategy=("ddp_find_unused_parameters_true"
                  if n_devices > 1 else "auto"),
        precision="bf16-mixed" if torch.cuda.is_available() else "32-true",
        accumulate_grad_batches=accumulate,
        logger=CSVLogger(save_dir=str(output), name="logs", version=""),
        callbacks=callbacks,
        use_distributed_sampler=False,
        num_sanity_val_steps=0,
        limit_train_batches=limit_train_batches or 1.0,
        limit_val_batches=limit_val_batches or 1.0)
    trainer.fit(model, datamodule=dm,
                ckpt_path=str(checkpoint) if checkpoint else None)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"training finished but wrote no checkpoint at {checkpoint_path}")
    log.info("trained EEG-To-Text -> %s", checkpoint_path)
    return checkpoint_path


__all__ = ["run_training"]
