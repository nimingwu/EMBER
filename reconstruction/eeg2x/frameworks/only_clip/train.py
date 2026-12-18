"""Train stage: the EEG encoder with its head, then the linear projection head.

The two training loops run in sequence: the framework model (encoder and head) is
trained first, then the projection head that maps its output into the image
embedding space. Encoders are built from the registry, so swapping one needs no
change here.

The trainer understands :class:`~eeg2x.encoders.base.EncoderSpec`:

* all encoders share one recipe: AdamW, flat learning rate, no scheduler;
* an encoder may override the learning rate for selected datasets, declared
  via ``EncoderSpec.learning_rate`` and ``learning_rate_datasets``. The training
  loop keeps a single code path.

All training artifacts pass through :func:`eeg2x.paths.require_v3_output`, and
HDF5 / feature-store reads go through ``require_benchmark_output``.

Checkpoints record ``artifact_type`` and ``state_layout``; the loader uses that
marker to choose the ``atm_s`` key-name migration path (see ``checkpoint.py``).
"""
from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from eeg2x import encoders as encoder_registry
from eeg2x.checkpoints import load_state_checkpoint
from eeg2x.data import (
    ATMH5Dataset, EmbeddingH5Dataset, artifact_manifest, discover_subject_h5,
    write_json,
)
from eeg2x.paths import require_v3_output
from eeg2x.protocol import sha256_file
from eeg2x.rawdata import require_benchmark_output

from .checkpoint import load_only_clip_checkpoint
from .embed import embed_split
from .model import OnlyClipModel, generation_alignment_loss
from .projection import EEGToImageProjection

if TYPE_CHECKING:
    from .pipeline import RunPaths

log = logging.getLogger("eeg2x.only_clip.train")

SEED = 2000
FRAMEWORK_LEARNING_RATE = 3e-4
DEFAULT_EPOCHS = 40
DEFAULT_BATCH_SIZE = 64
DEFAULT_PROJECTION_EPOCHS = 150
DEFAULT_PROJECTION_BATCH_SIZE = 1024
DEFAULT_PROJECTION_LR = 1e-3


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def _device(value: str) -> torch.device:
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {value!r} requested but CUDA is unavailable")
    return device


def h5_encoder_contract(paths: Sequence[str | Path]) -> Dict[str, object]:
    """Read the encoder input contract from HDF5 and check that all files agree."""
    channel_names: List[str] | None = None
    n_samples: int | None = None
    sampling_rate: float | None = None
    for path in paths:
        import h5py

        with h5py.File(path, "r") as h5:
            names = [
                value.decode("utf-8") if isinstance(value, bytes) else str(value)
                for value in h5["channel_names"][:]
            ]
            current_samples = int(h5["data"].shape[-1])
            current_rate = float(h5.attrs["sampling_rate"])
        if channel_names is None:
            channel_names = names
            n_samples = current_samples
            sampling_rate = current_rate
        elif (names != channel_names or current_samples != n_samples or
              current_rate != sampling_rate):
            raise ValueError("ATM HDF5 files disagree on encoder input contract")
    if channel_names is None or n_samples is None or sampling_rate is None:
        raise ValueError("ATM encoder contract needs at least one HDF5 file")
    return {
        "channel_names": channel_names,
        "n_chans": len(channel_names),
        "n_samples": n_samples,
        "sampling_rate": sampling_rate,
    }


def build_model(encoder_name: str, contract: Dict[str, object],
                subject_id: str) -> tuple[OnlyClipModel, Dict[str, object]]:
    """Build ``OnlyClipModel`` from the registry, returning the model and the
    model_config used by the checkpoint."""
    spec = encoder_registry.resolve(encoder_name)
    spec.require_packages()
    encoder_config = dict(contract)
    encoder_config.setdefault("subject_id", subject_id)
    encoder = encoder_registry.build(
        spec.name, n_chans=int(encoder_config["n_chans"]),
        n_samples=int(encoder_config["n_samples"]), config=encoder_config)
    model = OnlyClipModel(encoder)
    return model, {"encoder": spec.name, "encoder_config": encoder_config}


def _framework_loss(model: OnlyClipModel, predicted: Tensor,
                    target: Tensor) -> Tensor:
    return generation_alignment_loss(
        predicted, target, model.logit_scale, model.loss_func)


@torch.inference_mode()
def evaluate_model(model: OnlyClipModel, dataset: ATMH5Dataset, *,
                   device: torch.device, batch_size: int = 64) -> Dict[str, float]:
    """Test-set loss and top-1/top-5 retrieval accuracy."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    predicted_batches: List[Tensor] = []
    target_batches: List[Tensor] = []
    losses: List[float] = []
    for batch in loader:
        predicted = model(batch["eeg"].to(device)).float()
        target = batch["target"].to(device).float()
        losses.append(float(_framework_loss(model, predicted, target).item()))
        predicted_batches.append(predicted.cpu())
        target_batches.append(target.cpu())
    predicted_all = torch.cat(predicted_batches)
    target_all = torch.cat(target_batches)
    logits = model.logit_scale.detach().cpu() * predicted_all @ target_all.T
    labels = torch.arange(len(dataset))
    top1 = (logits.argmax(dim=1) == labels).float().mean()
    top5 = (logits.topk(min(5, logits.shape[1]), dim=1).indices ==
            labels[:, None]).any(dim=1).float().mean()
    return {"loss": float(np.mean(losses)),
            "top1": float(top1.item()), "top5": float(top5.item())}


def build_optimizer(model: nn.Module, *,
                    learning_rate: float = FRAMEWORK_LEARNING_RATE):
    """Framework recipe: AdamW at a flat learning rate, no schedule.

    An encoder may override the learning rate for selected datasets (LUNA on
    ThingsEEG); the optimizer class, weight decay and schedule are shared.
    """
    return torch.optim.AdamW(model.parameters(), lr=float(learning_rate)), None


def _atomic_torch_save(value: object, path: str | Path) -> Path:
    output = require_v3_output(Path(path))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, output)
    return output


def _write_manifest(checkpoint: Path, *, artifact_type: str,
                    source_h5: Sequence[Dict[str, object]],
                    config: Dict[str, object],
                    extra: Dict[str, object] | None = None) -> Path:
    value = artifact_manifest(
        artifact_type=artifact_type, source_h5=source_h5, config=config,
        extra={"checkpoint": str(checkpoint),
               "checkpoint_sha256": sha256_file(checkpoint), **(extra or {})})
    return write_json(checkpoint.with_suffix(checkpoint.suffix + ".manifest.json"),
                      value)


def train_encoder(paths: "RunPaths", *, epochs: int = DEFAULT_EPOCHS,
                  batch_size: int = DEFAULT_BATCH_SIZE, device: str = "cuda:0",
                  seed: int = SEED, overwrite: bool = False,
                  cache_eeg: bool = True,
                  ) -> tuple[OnlyClipModel, Path, Dict[str, object]]:
    """Train the encoder + ATM head and return ``(model, checkpoint, model_config)``.

    An existing ``atm_generation/model/final.pt`` is loaded directly unless
    ``overwrite`` is set.
    """
    output = require_v3_output(Path(paths.output))
    checkpoint = output / "atm_generation" / "model" / "final.pt"
    if checkpoint.is_file() and not overwrite:
        model, payload = load_only_clip_checkpoint(
            checkpoint, subject_id=paths.subject)
        log.info("reusing trained encoder checkpoint: %s", checkpoint)
        return model, checkpoint, dict(payload["model_config"])

    train_paths = discover_subject_h5(
        paths.h5, paths.subject, profile_id=paths.profile_id, split="train")
    test_paths = discover_subject_h5(
        paths.h5, paths.subject, profile_id=paths.profile_id, split="test")
    contract = h5_encoder_contract([*train_paths, *test_paths])
    seed_everything(seed)
    model, model_config = build_model(paths.encoder, contract, paths.subject)
    spec = encoder_registry.resolve(paths.encoder)
    target_device = _device(device)
    model = model.to(target_device)

    train_data = ATMH5Dataset(
        train_paths, paths.feature_store, profile_id=paths.profile_id,
        cache_eeg=cache_eeg, cache_features=True)
    test_data = ATMH5Dataset(
        test_paths, paths.feature_store, profile_id=paths.profile_id,
        cache_eeg=True, cache_features=True)
    try:
        loader = DataLoader(
            train_data, batch_size=batch_size, shuffle=True, num_workers=0,
            drop_last=True, generator=torch.Generator().manual_seed(seed))
        if len(loader) == 0:
            raise ValueError(
                f"batch_size={batch_size} exceeds the {len(train_data)} training rows")


        override_lr = spec.learning_rate_for(paths.dataset)
        effective_lr = (float(override_lr) if override_lr is not None
                        else FRAMEWORK_LEARNING_RATE)
        optimizer, scheduler = build_optimizer(model, learning_rate=effective_lr)
        if override_lr is not None:
            log.info("%s on %s uses the framework recipe with learning_rate=%g "
                     "(override; framework default %g); all other settings are "
                     "shared. See docs/LUNA_TRAINING_DEVIATION.md.",
                     spec.name, paths.dataset, effective_lr,
                     FRAMEWORK_LEARNING_RATE)
        else:
            log.info("%s on %s uses the framework recipe lr=%g.",
                     spec.name, paths.dataset, effective_lr)
        config: Dict[str, object] = {
            "subject_id": paths.subject, "mode": "generation",
            "profile_id": paths.profile_id, "epochs": epochs,
            "batch_size": batch_size, "learning_rate": effective_lr,
            "seed": seed, "encoder": spec.name,
            "optimizer_recipe": "framework_default",
            "learning_rate_source": ("encoder_spec" if override_lr is not None
                                     else "framework_default"),
        }
        sources = train_data.fingerprints + test_data.fingerprints
        history: List[Dict[str, float | int]] = []
        for epoch in range(1, epochs + 1):
            model.train()
            loss_sum = 0.0
            n_batches = 0
            for batch in loader:
                eeg = batch["eeg"].to(target_device, non_blocking=True)
                target = batch["target"].to(target_device, non_blocking=True).float()
                optimizer.zero_grad(set_to_none=True)
                predicted = model(eeg).float()
                loss = _framework_loss(model, predicted, target)
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                loss_sum += float(loss.item())
                n_batches += 1
            metrics = evaluate_model(model, test_data, device=target_device,
                                     batch_size=batch_size)
            row: Dict[str, float | int] = {
                "epoch": epoch,
                "train_loss": loss_sum / max(n_batches, 1),
                "test_loss": metrics["loss"],
                "test_top1": metrics["top1"],
                "test_top5": metrics["top5"],
            }
            history.append(row)
            write_json(output / "atm_generation" / "training_history.json", history)
            log.info("%s epoch %d/%d train=%.5f test=%.5f top1=%.4f top5=%.4f",
                     spec.name, epoch, epochs, row["train_loss"],
                     row["test_loss"], row["test_top1"], row["test_top5"])
            if epoch % 5 == 0:
                _atomic_torch_save({
                    "artifact_type": "atm_generation",
                    "state_layout": "v3",
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "epoch": epoch,
                    "config": config,
                    "model_config": model_config,
                    "source_h5": sources,
                    "feature_store": str(require_benchmark_output(paths.feature_store)),
                    "derived_inputs_used": False,
                }, output / "atm_generation" / "checkpoints" / f"epoch-{epoch:03d}.pt")
        checkpoint = _atomic_torch_save({
            "artifact_type": "atm_generation",
            "state_layout": "v3",
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epochs,
            "config": config,
            "model_config": model_config,
            "source_h5": sources,
            "feature_store": str(require_benchmark_output(paths.feature_store)),
            "metrics": history[-1],
            "derived_inputs_used": False,
        }, checkpoint)
        _write_manifest(
            checkpoint, artifact_type="atm_generation", source_h5=sources,
            config=config,
            extra={"feature_store": str(require_benchmark_output(paths.feature_store)),
                   "final_metrics": history[-1]})
        return model, checkpoint, model_config
    finally:
        train_data.close()
        test_data.close()


@torch.inference_mode()
def evaluate_projection(model: EEGToImageProjection, data: EmbeddingH5Dataset,
                        *, device: torch.device, batch_size: int) -> float:
    model.eval()
    loader = DataLoader(data, batch_size=batch_size, shuffle=False, num_workers=0)
    squared_error = 0.0
    element_count = 0
    for batch in loader:
        condition = batch["condition"].to(device)
        target = batch["target"].to(device)
        predicted = model(condition)
        squared_error += float(F.mse_loss(predicted, target, reduction="sum").item())
        element_count += target.numel()
    if element_count == 0:
        raise ValueError("projection evaluation needs at least one embedding")
    return squared_error / element_count


def train_projection(*, train_embeddings: str | Path,
                     test_embeddings: str | Path,
                     output_dir: str | Path,
                     epochs: int = DEFAULT_PROJECTION_EPOCHS,
                     batch_size: int = DEFAULT_PROJECTION_BATCH_SIZE,
                     learning_rate: float = DEFAULT_PROJECTION_LR,
                     device: str = "cuda:0", seed: int = SEED,
                     overwrite: bool = False) -> Path:
    """Train the single-layer ``Linear(D, D)`` that replaces the diffusion prior.

    Adam with a cosine schedule and warmup, MSE loss and gradient clipping.
    """
    from diffusers.optimization import get_cosine_schedule_with_warmup

    if epochs <= 0 or batch_size <= 0:
        raise ValueError("Invalid projection training configuration")
    output = require_v3_output(Path(output_dir))
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "final.pt"
    train_sha = sha256_file(train_embeddings)
    test_sha = sha256_file(test_embeddings)
    if checkpoint.is_file() and not overwrite:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if (payload.get("train_embedding_sha256") == train_sha and
                payload.get("test_embedding_sha256") == test_sha):
            log.info("reusing trained projection checkpoint: %s", checkpoint)
            return checkpoint
        log.info("projection checkpoint was trained on other embeddings; retraining")

    train_data = EmbeddingH5Dataset(train_embeddings, cache=True)
    test_data = EmbeddingH5Dataset(test_embeddings, cache=True)
    seed_everything(seed)
    target_device = _device(device)
    model = EEGToImageProjection().to(target_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)



    effective_batch = min(int(batch_size), len(train_data))
    loader = DataLoader(
        train_data, batch_size=effective_batch, shuffle=True, num_workers=0,
        drop_last=(len(train_data) >= int(batch_size)),
        generator=torch.Generator().manual_seed(seed))
    if len(loader) == 0:
        raise ValueError(
            "projection batch size exceeds the number of training embeddings")
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=500, num_training_steps=len(loader) * epochs)
    config = {
        "epochs": epochs, "batch_size": effective_batch,
        "learning_rate": learning_rate,
        "architecture": "Linear(1024,1024,bias=True)",
        "loss": "MSE", "optimizer": "Adam",
        "lr_scheduler": "cosine_with_500_warmup_steps", "seed": seed,
    }
    history: List[Dict[str, float | int]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for batch in loader:
            condition = batch["condition"].to(target_device)
            target = batch["target"].to(target_device)
            optimizer.zero_grad(set_to_none=True)
            predicted = model(condition)
            loss = F.mse_loss(predicted, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            lr_scheduler.step()
            loss_sum += float(loss.item())
        row: Dict[str, float | int] = {
            "epoch": epoch, "train_loss": loss_sum / max(len(loader), 1)}
        history.append(row)
        write_json(output / "training_history.json", history)
        log.info("Linear projection epoch %d/%d loss=%.6f",
                 epoch, epochs, row["train_loss"])
        if epoch % 25 == 0:
            _atomic_torch_save({
                "artifact_type": "atm_linear_projection",
                "model_state": model.state_dict(), "epoch": epoch,
                "config": config, "source_h5": train_data.source_h5,
                "train_embedding_artifact": str(train_data.path),
                "train_embedding_sha256": train_sha,
                "test_embedding_sha256": test_sha,
                "derived_inputs_used": False,
            }, output / "checkpoints" / f"epoch-{epoch:03d}.pt")
    test_mse = evaluate_projection(
        model, test_data, device=target_device, batch_size=batch_size)
    final_metrics = {**history[-1], "test_mse": test_mse}
    checkpoint = _atomic_torch_save({
        "artifact_type": "atm_linear_projection",
        "model_state": model.state_dict(), "epoch": epochs,
        "config": config, "source_h5": train_data.source_h5,
        "train_embedding_artifact": str(train_data.path),
        "test_embedding_artifact": str(test_data.path),
        "train_embedding_sha256": train_sha,
        "test_embedding_sha256": test_sha,
        "metrics": final_metrics, "derived_inputs_used": False,
    }, checkpoint)
    _write_manifest(
        checkpoint, artifact_type="atm_linear_projection",
        source_h5=train_data.source_h5, config=config,
        extra={"train_embedding_artifact": str(train_data.path),
               "test_embedding_artifact": str(test_data.path),
               "final_metrics": final_metrics})
    return checkpoint


def train_framework(paths: "RunPaths", *, epochs: int = DEFAULT_EPOCHS,
                    batch_size: int = DEFAULT_BATCH_SIZE,
                    projection_epochs: int = DEFAULT_PROJECTION_EPOCHS,
                    projection_batch_size: int = DEFAULT_PROJECTION_BATCH_SIZE,
                    device: str = "cuda:0", seed: int = SEED,
                    overwrite: bool = False, cache_eeg: bool = True) -> Path:
    """Full training chain: encoder + ATM head, training-set embeddings, Linear projection head.

    Returns the projection-head checkpoint; the later ``project`` stage uses it
    directly.
    """
    output = require_v3_output(Path(paths.output))
    (output / "atm_generation" / "model").mkdir(parents=True, exist_ok=True)
    (output / "projection" / "model").mkdir(parents=True, exist_ok=True)

    model, encoder_checkpoint, _ = train_encoder(
        paths, epochs=epochs, batch_size=batch_size, device=device, seed=seed,
        overwrite=overwrite, cache_eeg=cache_eeg)



    train_embeddings = embed_split(
        model, subject_id=paths.subject, h5_dir=paths.h5,
        feature_store=paths.feature_store, checkpoint=encoder_checkpoint,
        output_dir=output / "embeddings", split="train",
        profile_id=paths.profile_id, device=device, overwrite=overwrite)
    test_embeddings = embed_split(
        model, subject_id=paths.subject, h5_dir=paths.h5,
        feature_store=paths.feature_store, checkpoint=encoder_checkpoint,
        output_dir=output / "embeddings", split="test",
        profile_id=paths.profile_id, device=device, overwrite=overwrite)

    return train_projection(
        train_embeddings=train_embeddings, test_embeddings=test_embeddings,
        output_dir=output / "projection" / "model",
        epochs=projection_epochs, batch_size=projection_batch_size,
        device=device, seed=seed, overwrite=overwrite)


__all__ = [
    "DEFAULT_BATCH_SIZE", "DEFAULT_EPOCHS", "DEFAULT_PROJECTION_EPOCHS",
    "FRAMEWORK_LEARNING_RATE", "build_model", "build_optimizer",
    "h5_encoder_contract", "train_encoder", "train_framework", "train_projection",
]
