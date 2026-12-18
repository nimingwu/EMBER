"""A single run: upstream model factory + BrainModule + explicit artifact lifecycle.

No optimizer, trained model, or early-stopping state is shared between runs.
The grid launcher runs this entry point in a fresh subprocess for each run.
"""

from __future__ import annotations
import time
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from .config import FOUNDATION_MODELS
from .data import make_loaders
from .evaluation import full_retrieval
from .io import read_json, write_json, write_rows
from .upstream import verify_runtime


def resolve_model(
    upstream_root: Path,
    name: str,
    official_input: bool = False,
    input_policy: str = "official",
    num_subjects: int = 0,
):
    from .models import LOCAL_MODEL_NAMES, LOCAL_WRAPPERS

    if name in LOCAL_MODEL_NAMES:
        return {
            "local_model": name,
            "num_subjects": int(num_subjects),
            "downstream_model_wrapper": LOCAL_WRAPPERS[name],
            "official_input": False,
        }

    from neuralbench.registry import load_yaml_config

    cfg = load_yaml_config(
        upstream_root / "neuroai" / "neuralbench-repo" / "neuralbench" / "models" / f"{name}.yaml"
    )
    brain = cfg["brain_model_config"]
    brain.pop("=replace=", None)
    wrapper = cfg.get("downstream_model_wrapper")
    if input_policy not in ("official", "glim"):
        raise ValueError(f"Unknown model input policy: {input_policy}")
    if wrapper:
        if input_policy == "glim":
            wrapper.pop("on_the_fly_preprocessor", None)
        wrapper["aggregation"] = "mean"
        wrapper["probe_config"] = "linear"
    return {
        "brain_model_config": brain,
        "downstream_model_wrapper": wrapper,
        "original_neuro_config" if official_input else "unused_original_neuro_config": cfg.get(
            "data", {}
        ),
        "official_input": official_input,
    }


def build_module(
    cfg: dict, name: str, seed: int, loaders: dict, resolved: dict, scaler_state: dict | None = None
):
    import lightning.pytorch as pl
    from neuralbench.model_factory import build_brain_model
    from neuralbench.modules import DownstreamWrapper
    from neuralbench.pl_module import BrainModule
    from neuraltrain.losses import BaseLoss
    from neuraltrain.metrics.metrics import TopkAcc
    from neuraltrain.models import BaseModelConfig
    from neuraltrain.optimizers import LightningOptimizer
    from neuraltrain.utils import StandardScaler

    pl.seed_everything(seed, workers=True)
    from .models import build_local_model_config

    if resolved.get("local_model"):
        model_config = build_local_model_config(
            resolved["local_model"], resolved.get("num_subjects", 0)
        )
    else:
        model_config = BaseModelConfig.model_validate(resolved["brain_model_config"])
    wrapper_cfg = resolved["downstream_model_wrapper"]
    wrapper = DownstreamWrapper.model_validate(wrapper_cfg) if wrapper_cfg else None
    loss_config = BaseLoss.model_validate(
        {"name": "ClipLoss", "norm_kind": "y", "temperature": False, "symmetric": False}
    )
    pinned = (
        name in FOUNDATION_MODELS
        and loaders["train"].dataset.metadata.get("split_policy") == "neuralbench_things_timeline"
    )
    from .pretrained import pinned_pretrained

    with pinned_pretrained(model_config, name) if pinned else nullcontext(None) as source:
        model, n_params, n_trainable = build_brain_model(
            brain_model_config=model_config,
            downstream_model_wrapper=wrapper,
            pretrained_weights_fname=None,
            train_loader=loaders["train"],
            loss=loss_config,
        )
    if name in cfg["training"].get("activation_checkpoint_models", []):
        from .activation_memory import enable_activation_checkpointing

        blocks = enable_activation_checkpointing(model, name)
        print(f"Activation checkpointing enabled: {blocks}", flush=True)
    scaler = None
    if loaders["train"].dataset.metadata["modality"] in ("text", "audio"):
        scaler = StandardScaler(dim=1)
        if scaler_state is None:
            ds = loaders["train"].dataset
            from .target_scaling import fit_target_scaler

            scaler = fit_target_scaler(ds.embeddings, ds.target_indices, ds.rows)
            scaler_state = {
                "mean": scaler._mean.tolist(),
                "var": scaler._var.tolist(),
                "scale": scaler._scale.tolist(),
                "n": scaler._n_samples_seen,
            }
        else:
            scaler._mean = torch.tensor(scaler_state["mean"], dtype=torch.float32)
            scaler._var = torch.tensor(scaler_state["var"], dtype=torch.float32)
            scaler._scale = torch.tensor(scaler_state["scale"], dtype=torch.float32)
            scaler._n_samples_seen = scaler_state["n"]
    train = cfg["training"]
    optimizer = LightningOptimizer.model_validate(
        {
            "optimizer": {
                "name": "AdamW",
                "lr": train["learning_rate"],
                "kwargs": {"weight_decay": train["weight_decay"]},
            },
            "scheduler": {
                "name": "OneCycleLR",
                "kwargs": {
                    "max_lr": train["learning_rate"],
                    "pct_start": train["warmup_fraction"],
                    "anneal_strategy": "cos",
                },
            },
            "interval": "step",
        }
    )

    class RetrievalModule(BrainModule):
        def transfer_batch_to_device(self, batch, device, dataloader_idx):
            return batch.to(device)

    module = RetrievalModule(
        model=model,
        loss=loss_config.build(),
        metrics={"batch_top1_acc": TopkAcc(topk=1), "batch_top5_acc": TopkAcc(topk=5)},
        lightning_optimizer_config=optimizer,
        target_scaler=scaler,
    )
    loaders["train"].generator.manual_seed(train["data_seed"])
    return (
        module,
        scaler_state,
        {"total": n_params, "trainable": n_trainable, "pretrained_source": source},
    )


def predict(module, loader, device: str):
    module.to(device).eval()
    predictions, targets, rows = ([], [], [])
    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(device)
            predictions.append(module.model_forward(batch).detach().cpu())
            target = batch.data["target"]
            if module.target_scaler is not None:
                target = module.target_scaler.transform(target)
            targets.append(target.detach().cpu())
            rows.extend(batch.rows)
    return (torch.cat(predictions), torch.cat(targets), rows)


def validate_resume(cfg, root, dataset, model, seed, checkpoint):
    """Resume only this run; allow changes to the read cache, not the protocol."""
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_relative_to(root.resolve()) or not checkpoint.is_file():
        raise ValueError("Resume checkpoint must be a file inside this run directory")
    snapshot = read_json(root / "experiment.json")
    if (snapshot["dataset"], snapshot["model"], snapshot["seed"]) != (dataset, model, seed):
        raise ValueError("Resume experiment identity mismatch")
    original, current = (deepcopy(snapshot["config"]), deepcopy(cfg))
    for config in (original, current):
        config["training"].pop("shard_cache", None)
    if original != current:
        raise ValueError("Resume may only change shard_cache settings")
    if read_json(root / "status.json")["status"] == "complete":
        raise ValueError("Cannot resume a completed run")
    return snapshot


def run(
    cfg: dict,
    dataset: str,
    model: str,
    seed: int,
    device: str = "cuda",
    resume_checkpoint: Path | None = None,
) -> dict:
    verify_runtime(Path(cfg["upstream_root"]))
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger

    if model not in cfg["models"] or seed not in cfg["seeds"]:
        raise ValueError("Run is outside the configured experiment matrix")
    root = Path(cfg["output_root"]) / dataset / model / f"seed-{seed}"
    original_snapshot = None
    if resume_checkpoint is not None:
        original_snapshot = validate_resume(cfg, root, dataset, model, seed, resume_checkpoint)
    else:
        root.mkdir(parents=True, exist_ok=False)
    write_json(root / "status.json", {"status": "running"})
    try:
        loaders = make_loaders(cfg, dataset, model)
        n_subjects = len(loaders["train"].dataset.subject_ids)
        resolved = resolve_model(
            Path(cfg["upstream_root"]),
            model,
            official_input="foundation_model" in loaders["train"].dataset.metadata,
            input_policy=cfg["training"].get("model_input_policy", "official"),
            num_subjects=n_subjects,
        )
        module, scaler_state, params = build_module(cfg, model, seed, loaders, resolved)
        metadata = loaders["train"].dataset.metadata
        if original_snapshot is not None and original_snapshot["cache_id"] != metadata["cache_id"]:
            raise ValueError("Resume data cache changed")
        snapshot = {
            "config": cfg,
            "dataset": dataset,
            "model": model,
            "seed": seed,
            "resolved_model": resolved,
            "target_scaler": scaler_state,
            "cache_id": metadata["cache_id"],
            "input_frequency": loaders["train"].dataset.frequency,
            "input_channels": loaders["train"].dataset.channel_names,
            "parameters": params,
        }
        if original_snapshot is None:
            write_json(root / "experiment.json", snapshot)
        if original_snapshot is not None:
            state = torch.load(resume_checkpoint, map_location="cpu", weights_only=True)
            if not state.get("optimizer_states") or not state.get("lr_schedulers"):
                raise ValueError("Resume checkpoint lacks optimizer/scheduler state")
            snapshot.update(
                resume_checkpoint=str(resume_checkpoint),
                checkpoint_epoch=int(state["epoch"]),
                checkpoint_global_step=int(state["global_step"]),
            )
            del state
        monitor = cfg["training"]["monitor"]
        checkpoint = ModelCheckpoint(
            dirpath=root / "checkpoints", filename="best", monitor=monitor, mode="max", save_top_k=1
        )
        latest = ModelCheckpoint(
            dirpath=root / "checkpoints",
            filename="latest",
            monitor=None,
            save_top_k=1,
            enable_version_counter=False,
        )
        stopper = EarlyStopping(
            monitor=monitor, mode="max", patience=cfg["training"]["patience"], check_finite=True
        )
        trainer = pl.Trainer(
            accelerator="cpu" if device == "cpu" else "gpu",
            devices=1,
            max_epochs=cfg["training"]["epochs"],
            precision=cfg["training"]["precision"],
            gradient_clip_val=cfg["training"]["gradient_clip"],
            callbacks=[checkpoint, latest, stopper],
            logger=CSVLogger(str(root), name="logs"),
            num_sanity_val_steps=0,
            log_every_n_steps=1,
            enable_model_summary=False,
            default_root_dir=str(root),
        )
        start = time.perf_counter()
        trainer.fit(
            module,
            train_dataloaders=loaders["train"],
            val_dataloaders=loaders["val"],
            ckpt_path=str(resume_checkpoint) if resume_checkpoint is not None else None,
        )
        elapsed = time.perf_counter() - start
        if not checkpoint.best_model_path:
            raise RuntimeError("Training produced no validation-selected checkpoint")
        best = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=True)
        module.load_state_dict(best["state_dict"], strict=True)
        torch.save(
            {"state_dict": module.state_dict(), "target_scaler": scaler_state}, root / "weights.pt"
        )
        predictions, targets, rows = predict(module, loaders["test"], device)
        metrics = full_retrieval(predictions, targets, rows)
        np.savez(root / "predictions.npz", predictions=predictions.numpy(), targets=targets.numpy())
        write_rows(root / "test_samples.jsonl", rows)
        metrics.update(
            dataset=dataset,
            model=model,
            seed=seed,
            training_seconds=elapsed,
            best_epoch=int(best["epoch"]),
            best_validation=float(checkpoint.best_model_score),
            cache_id=metadata["cache_id"],
        )
        if original_snapshot is not None:
            metrics["resumed_from_checkpoint"] = str(resume_checkpoint)
            metrics["resume_checkpoint_epoch"] = snapshot["checkpoint_epoch"]
            metrics["training_seconds_scope"] = "Current training session"
            metrics["stochastic_continuation_exact"] = False
        write_json(root / "metrics.json", metrics)
        write_json(root / "status.json", {"status": "complete"})
        return metrics
    except Exception as exc:
        write_json(
            root / "status.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        )
        raise


def evaluate_run(run_dir: Path, device: str = "cuda"):
    snapshot = read_json(run_dir / "experiment.json")
    cfg = snapshot["config"]
    verify_runtime(Path(cfg["upstream_root"]))
    loaders = make_loaders(cfg, snapshot["dataset"], snapshot["model"])
    if loaders["test"].dataset.metadata["cache_id"] != snapshot["cache_id"]:
        raise ValueError("Cannot re-evaluate weights against a different prepared dataset")
    module, _, _ = build_module(
        cfg,
        snapshot["model"],
        snapshot["seed"],
        loaders,
        snapshot["resolved_model"],
        snapshot["target_scaler"],
    )
    saved = torch.load(run_dir / "weights.pt", map_location="cpu", weights_only=True)
    module.load_state_dict(saved["state_dict"], strict=True)
    predictions, targets, rows = predict(module, loaders["test"], device)
    result = full_retrieval(predictions, targets, rows)
    write_json(run_dir / "reevaluation.json", result)
    return result
