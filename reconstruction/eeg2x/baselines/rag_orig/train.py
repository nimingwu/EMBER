"""Training and index-building entry for the RAG EEG-to-Text baseline.

Two stages run here, both writing under ``artifacts/<dataset>/rag_orig``:

1. train the EEG encoder with a cosine-alignment loss against frozen
   ``all-mpnet-base-v2`` sentence embeddings;
2. encode the training split into the retrieval index used by the inference
   runner.

LLM refinement runs at inference time.
"""
from __future__ import annotations

import logging
from pathlib import Path

import h5py
import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader

from eeg2x.data import write_json
from eeg2x import sources
from eeg2x.datasets import DatasetSpec
from eeg2x.paths import V2_TEXT_ROOT, V3_ROOT, require_v3_output
from eeg2x.protocol import SEED
from eeg2x.seeding import seed_everything, seed_worker

from .rag_text.dataset import RAGDataModule, RAGDataset
from .rag_text.module import RAGTextModule
from .rag_text.retrieval import RetrievalIndex, index_dir_of
from .rag_text.targets import SBERT_MODEL, build_targets
from .runner import DEFAULT_LLM

log = logging.getLogger("eeg2x.baselines.rag_orig.train")


def _paths(dataset: DatasetSpec) -> tuple[Path, Path]:
    track = sources.rag_run(dataset.name)
    h5_dir = V2_TEXT_ROOT / track.h5
    output = require_v3_output(
        V3_ROOT / "artifacts" / dataset.name / "rag_orig")
    if not h5_dir.is_dir():
        raise FileNotFoundError(f"missing RAG HDF5 directory: {h5_dir}")
    return h5_dir, output


def _h5_shape(h5_dir: Path) -> tuple[int, int]:
    files = sorted(h5_dir.glob("*_sentences.h5"))
    if not files:
        raise FileNotFoundError(f"no *_sentences.h5 under {h5_dir}")
    with h5py.File(files[0], "r") as h5:
        shape = tuple(h5["data"].shape if "data" in h5 else h5["eeg"].shape)
    if len(shape) != 3:
        raise ValueError(f"{files[0]}: expected 3-D data, got {shape}")
    return int(shape[1]), int(shape[2])


def _build_index(
    h5_dir: Path,
    output: Path,
    targets: dict,
    *,
    batch_size: int = 64,
    num_workers: int = 2,
) -> Path:
    checkpoint = output / "checkpoints" / "last.ckpt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"cannot build index without {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    hparams = state.get("hyper_parameters", {})
    keys = ("n_channels", "n_times", "out_dim", "width", "n_res_blocks",
            "dropout", "lr", "weight_decay", "max_epochs")
    model = RAGTextModule(**{key: hparams[key] for key in keys
                             if key in hparams})
    model.load_state_dict(state.get("state_dict", state), strict=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    dataset = RAGDataset(str(h5_dir), "train", None)
    loader = DataLoader(
        dataset, batch_size=int(batch_size), shuffle=False,
        num_workers=int(num_workers), worker_init_fn=seed_worker)
    embeds: list[np.ndarray] = []
    rows: list[int] = []
    with torch.no_grad():
        for batch in loader:
            encoded = model.decode(
                batch["eeg"].float().to(device)).float().cpu().numpy()
            embeds.append(encoded)
            rows.extend(int(row) for row in batch["__row__"])
    embeds_array = np.concatenate(embeds, axis=0)
    if len(rows) != len(targets["texts"]):
        raise SystemExit(
            f"encoded {len(rows)} train rows but targets have "
            f"{len(targets['texts'])} rows")
    index = RetrievalIndex.build(
        embeds_array, targets["sample_ids"], targets["texts"],
        source_fingerprint=targets["fingerprint"])
    bad = sorted({sid for sid in index.sample_ids if "_train_" not in sid})
    if bad:
        raise SystemExit(
            f"retrieval index contains non-train rows ({len(bad)}); "
            f"examples: {bad[:3]}")
    destination = index_dir_of(output)
    index.save(destination)
    log.info("built RAG index: %s (%d items)", destination, len(index))
    return destination


def run_training(
    dataset: DatasetSpec,
    *,
    epochs: int = 200,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    width: int = 64,
    n_res_blocks: int = 3,
    dropout: float = 0.3,
    devices: int = 1,
    num_workers: int = 2,
    limit_train_batches: int | None = None,
    limit_val_batches: int | None = None,
    target_device: str = "cpu",
    force_targets: bool = False,
    overwrite: bool = False,
    checkpoint: str | Path | None = None,
) -> Path:
    """Train the RAG encoder, build the train-only index, return the checkpoint."""
    seed_everything(SEED)
    h5_dir, output = _paths(dataset)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoints" / "last.ckpt"
    index_path = index_dir_of(output)

    if checkpoint_path.is_file() and index_path.is_dir() and not overwrite \
            and checkpoint is None:
        log.info("reusing trained RAG checkpoint and index under %s", output)
        return checkpoint_path

    n_channels, n_times = _h5_shape(h5_dir)
    n_devices = max(1, int(devices))
    accumulate = max(1, 576 // (int(batch_size) * n_devices))
    targets = build_targets(
        str(h5_dir), "train", output, model_name=SBERT_MODEL,
        device=target_device, force=force_targets)
    val_targets = build_targets(
        str(h5_dir), "val", output, model_name=SBERT_MODEL,
        device=target_device, force=force_targets)

    write_json(output / "train_config.json", {
        "model": "rag_orig",
        "dataset": dataset.name,
        "mode": "train",
        "h5_dir": str(h5_dir),
        "checkpoint": str(checkpoint) if checkpoint else None,
        "sbert_model": SBERT_MODEL,
        "llm_id": DEFAULT_LLM,
        "target_fingerprint": targets["fingerprint"],
        "n_targets": int(len(targets["texts"])),
        "n_channels": n_channels,
        "n_times": n_times,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "accumulate_grad_batches": accumulate,
        "devices": n_devices,
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "width": int(width),
        "n_res_blocks": int(n_res_blocks),
        "dropout": float(dropout),
        "seed": SEED,
    })

    if not checkpoint_path.is_file() or overwrite or checkpoint is not None:
        dm = RAGDataModule(
            str(h5_dir), train_targets=targets, val_targets=val_targets,
            bsz_train=int(batch_size), bsz_val=24, bsz_test=24,
            num_workers=int(num_workers))
        model = RAGTextModule(
            n_channels=n_channels, n_times=n_times,
            width=int(width), n_res_blocks=int(n_res_blocks),
            dropout=float(dropout), lr=float(lr),
            weight_decay=float(weight_decay), max_epochs=int(epochs))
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
        trainer.fit(
            model,
            train_dataloaders=dm.train_dataloader(),
            val_dataloaders=dm.val_dataloader(),
            ckpt_path=str(checkpoint) if checkpoint else None)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"training finished but wrote no {checkpoint_path}")

    _build_index(h5_dir, output, targets, num_workers=num_workers)
    log.info("trained RAG -> %s; index -> %s", checkpoint_path, index_path)
    return checkpoint_path


__all__ = ["run_training"]
