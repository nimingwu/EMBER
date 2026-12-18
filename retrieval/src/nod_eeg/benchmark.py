"""NeuralBench-model training and evaluation over the immutable NOD cache."""

from __future__ import annotations
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.signal import resample

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ModuleNotFoundError:
    DataLoader = object
    Dataset = object
from .config import FOUNDATION_MODELS, cache_root, run_directory
from .io import read_json, read_rows, write_json, write_rows
from .preparation import validate_rows

MODEL_RATES = {"labram": 200, "reve": 200, "luna": 256}
MODEL_PATCH_SIZES = {"reve": 200}


class RetrievalBatch:
    def __init__(self, data: dict[str, torch.Tensor], rows: list[dict]):
        self.data, self.rows = (data, rows)

    def to(self, device, **kwargs):
        return RetrievalBatch(
            {key: value.to(device, **kwargs) for key, value in self.data.items()}, self.rows
        )


def collate(samples):
    import torch

    values, rows = zip(*samples)
    return RetrievalBatch(
        {key: torch.stack([value[key] for value in values]) for key in values[0]}, list(rows)
    )


def _normalise(eeg: np.ndarray, model: str, stats: dict) -> np.ndarray:
    """Only scale/normalization required by NeuralBench model configurations.

    The shared baseline correction cancels a recording mean/median, therefore
    division by IQR or standard deviation is equivalent to normalizing the
    recording before epoch baseline correction.  Clipping remains intentionally
    explicit and never introduces a second frequency filter.
    """
    if model in FOUNDATION_MODELS:
        if model == "labram":
            return eeg * 10000.0
        if model == "reve":
            return np.clip(eeg / np.asarray(stats["std"], dtype=np.float32)[:, None], -15.0, 15.0)
        return eeg
    return np.clip(eeg / np.asarray(stats["iqr"], dtype=np.float32)[:, None], -20.0, 20.0)


class NodDataset(Dataset):
    def __init__(self, root: Path, phase: str, model: str):
        import torch

        self.root = root
        self.metadata = read_json(root / "metadata.json")
        all_rows = read_rows(root / "samples.jsonl")
        validate_rows(all_rows)
        self.rows = [row for row in all_rows if row["split"] == phase]
        if not self.rows:
            raise ValueError(f"NOD {phase} split is empty")
        self.model = model
        self.frequency = MODEL_RATES.get(model, float(self.metadata["frequency"]))
        self.source_frequency = float(self.metadata["frequency"])
        self.resampled_time_samples = round(
            self.metadata["shape"][1] * self.frequency / self.source_frequency
        )
        self.required_patch_size = MODEL_PATCH_SIZES.get(model)
        self.model_input_time_samples = max(
            self.resampled_time_samples, self.required_patch_size or 0
        )
        self.right_zero_padding_samples = (
            self.model_input_time_samples - self.resampled_time_samples
        )
        self.subject_ids = {
            subject: index for index, subject in enumerate(sorted({r["subject"] for r in all_rows}))
        }
        targets = read_json(root / "targets.json")
        self.target_ids = sorted(targets)
        self.target_indices = {target_id: index for index, target_id in enumerate(self.target_ids)}
        embedding = read_json(root / "embeddings.json")
        if embedding["target_ids"] != self.target_ids:
            raise ValueError("NOD embeddings belong to a different target manifest")
        if embedding["dataset_cache_id"] != self.metadata["cache_id"]:
            raise ValueError("NOD embeddings belong to a different EEG cache")
        self.embeddings = np.load(root / "embeddings.npy", mmap_mode="r", allow_pickle=False)
        self.positions = torch.tensor(self.metadata["channel_positions"], dtype=torch.float32)
        if model != "luna":
            low, high = (self.positions.amin(dim=0), self.positions.amax(dim=0))
            span = high - low
            span[span == 0] = 1
            self.positions = (self.positions - low) / span
        self.channel_names = self.metadata["channel_names"]
        self.extractors = {
            "neuro": SimpleNamespace(
                frequency=self.frequency, _channels=dict.fromkeys(self.channel_names)
            )
        }
        self._shards: dict[str, np.ndarray] = {}

    def __len__(self):
        return len(self.rows)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_shards"] = {}
        state["embeddings"] = None
        return state

    def __getitem__(self, index):
        import torch

        row = self.rows[index]
        if row["shard"] not in self._shards:
            self._shards[row["shard"]] = np.load(
                self.root / row["shard"], mmap_mode="r", allow_pickle=False
            )
        eeg = np.array(self._shards[row["shard"]][row["row"]], copy=True)
        length = int(row["valid_length"])
        if length <= 0 or length > eeg.shape[-1]:
            raise ValueError(
                f"invalid NOD valid_length={length} for stored epoch of {eeg.shape[-1]} samples"
            )
        eeg = eeg[:, :length]
        if self.frequency != self.source_frequency:
            length = round(length * self.frequency / self.source_frequency)
            eeg = resample(eeg, length, axis=-1).astype(np.float32, copy=False)
        eeg = _normalise(
            eeg, self.model, self.metadata["recording_normalizers"][row["recording_id"]]
        )
        valid_samples = eeg.shape[-1]
        if eeg.shape[-1] < self.model_input_time_samples:
            eeg = np.pad(eeg, ((0, 0), (0, self.model_input_time_samples - eeg.shape[-1])))
        if eeg.shape[-1] != self.model_input_time_samples:
            raise ValueError(
                f"{self.model} input has {eeg.shape[-1]} samples; expected {self.model_input_time_samples}"
            )
        mask = np.arange(eeg.shape[-1]) < valid_samples
        if self.embeddings is None:
            self.embeddings = np.load(
                self.root / "embeddings.npy", mmap_mode="r", allow_pickle=False
            )
        target = np.array(self.embeddings[self.target_indices[row["target_id"]]], copy=True)
        return (
            {
                "neuro": torch.from_numpy(eeg),
                "target": torch.from_numpy(target),
                "subject_id": torch.tensor(self.subject_ids[row["subject"]]),
                "channel_positions": self.positions,
                "valid_mask": torch.from_numpy(mask),
            },
            row,
        )


def make_loaders(cfg: dict, model: str) -> dict[str, DataLoader]:
    loaders = {}
    for phase in ("train", "val", "test"):
        dataset = NodDataset(cache_root(cfg), phase, model)
        loaders[phase] = DataLoader(
            dataset,
            batch_size=cfg["training"]["batch_size"],
            shuffle=phase == "train",
            num_workers=cfg["training"]["workers"],
            persistent_workers=cfg["training"]["workers"] > 0,
            collate_fn=collate,
            generator=torch.Generator().manual_seed(cfg["training"]["data_seed"]),
        )
    return loaders


def _upstream_model_config(cfg: dict, model: str) -> tuple[dict, dict | None]:
    from neuralbench.registry import load_yaml_config

    path = (
        Path(cfg["upstream_root"])
        / "neuroai"
        / "neuralbench-repo"
        / "neuralbench"
        / "models"
        / f"{model}.yaml"
    )
    if not path.is_file():
        raise FileNotFoundError(f"Pinned NeuralBench model config is missing: {path}")
    source = load_yaml_config(path)
    brain = dict(source["brain_model_config"])
    brain.pop("=replace=", None)
    wrapper = (
        dict(source["downstream_model_wrapper"]) if source.get("downstream_model_wrapper") else None
    )
    if wrapper:
        wrapper["aggregation"] = "mean"
        wrapper["probe_config"] = "linear"
    return (brain, wrapper)


def extract_targets(cfg: dict, device: str = "cuda", batch_size: int = 8) -> dict:
    from neuralset.events.etypes import Image
    from neuralset.extractors.image import HuggingFaceImage

    root = cache_root(cfg)
    metadata = read_json(root / "metadata.json")
    if (root / "embeddings.json").exists():
        raise FileExistsError(
            "NOD target embeddings already exist; use a new cache_root to regenerate"
        )
    targets = read_json(root / "targets.json")
    ids = sorted(targets)
    extractor = HuggingFaceImage(
        model_name="facebook/dinov2-giant",
        layers=0.6667,
        token_aggregation="mean",
        imsize=518,
        aggregation="trigger",
        device=device,
        batch_size=batch_size,
        dtype="float32",
        infra={"folder": str(root / "target_extractor_cache"), "cluster": None},
    )
    events = [
        Image(filepath=targets[target_id]["image"], start=0, duration=1, timeline=target_id)
        for target_id in ids
    ]
    values = np.stack([np.asarray(value).reshape(-1) for value in extractor._get_data(events)])
    if values.shape != (len(ids), 1536) or not np.isfinite(values).all():
        raise ValueError(f"Unexpected DINOv2-Giant NOD target shape: {values.shape}")
    np.save(root / "embeddings.npy", values.astype(np.float32), allow_pickle=False)
    write_json(
        root / "embeddings.json",
        {
            "target_ids": ids,
            "shape": list(values.shape),
            "dataset_cache_id": metadata["cache_id"],
            "extractor": extractor.model_dump(mode="json"),
            "model_commit": getattr(extractor.model.config, "_commit_hash", None),
        },
    )
    return {"targets": len(ids), "shape": list(values.shape)}


def full_retrieval(predictions: torch.Tensor, targets: torch.Tensor, rows: list[dict]) -> dict:
    from neuralbench.callbacks import TestFullRetrievalMetrics
    from neuraltrain.metrics.metrics import Rank, TopkAcc

    if len(rows) != len(predictions) or targets.shape != predictions.shape:
        raise ValueError("Prediction, target, and NOD sample order differ")
    metrics = {f"test/full_retrieval/top{k}_acc_subject-agg": TopkAcc(topk=k) for k in (1, 5, 10)}
    metrics["test/full_retrieval/median_rank_subject-agg"] = Rank(reduction="median")
    values = TestFullRetrievalMetrics._get_test_full_metrics(
        y_pred=predictions.cpu(),
        y_true=targets.cpu(),
        groups_pred=[r["target_id"] for r in rows],
        subjects_pred=[r["subject"] for r in rows],
        metrics=metrics,
        step_name="test",
        retrieval_set_size=None,
    )
    return {
        **{key: float(value) for key, value in values.items()},
        "n_candidates": len({r["target_id"] for r in rows}),
        "n_subject_target_queries": len({(r["subject"], r["target_id"]) for r in rows}),
    }


def _predict(module, loader, device: str):
    import torch

    module.to(device).eval()
    predictions, targets, rows = ([], [], [])
    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(device)
            predictions.append(module.model_forward(batch).detach().cpu())
            targets.append(batch.data["target"].detach().cpu())
            rows.extend(batch.rows)
    return (torch.cat(predictions), torch.cat(targets), rows)


def run(cfg: dict, model: str, seed: int, device: str = "cuda") -> dict:
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    from neuralbench.model_factory import build_brain_model
    from neuralbench.modules import DownstreamWrapper
    from neuralbench.pl_module import BrainModule
    from neuraltrain.losses import BaseLoss
    from neuraltrain.metrics.metrics import TopkAcc
    from neuraltrain.models import BaseModelConfig
    from neuraltrain.optimizers import LightningOptimizer

    if model not in cfg["models"] or seed not in cfg["seeds"]:
        raise ValueError("Run is outside the configured NOD matrix")
    root = run_directory(cfg, model, seed)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "status.json", {"status": "running"})
    try:
        pl.seed_everything(seed, workers=True)
        loaders = make_loaders(cfg, model)
        from eegbench.models import LOCAL_MODEL_NAMES

        if model in LOCAL_MODEL_NAMES:
            from eegbench.training import build_module, resolve_model

            resolved = resolve_model(
                Path(cfg["upstream_root"]),
                model,
                num_subjects=len(loaders["train"].dataset.subject_ids),
            )
            module, _, parameters = build_module(cfg, model, seed, loaders, resolved)
            resolved_model = resolved
        else:
            brain_cfg, wrapper_cfg = _upstream_model_config(cfg, model)
            model_config = BaseModelConfig.model_validate(brain_cfg)
            wrapper = DownstreamWrapper.model_validate(wrapper_cfg) if wrapper_cfg else None
            loss_config = BaseLoss.model_validate(
                {"name": "ClipLoss", "norm_kind": "y", "temperature": False, "symmetric": False}
            )
            model_object, n_params, n_trainable = build_brain_model(
                brain_model_config=model_config,
                downstream_model_wrapper=wrapper,
                pretrained_weights_fname=None,
                train_loader=loaders["train"],
                loss=loss_config,
            )
            optimizer = LightningOptimizer.model_validate(
                {
                    "optimizer": {
                        "name": "AdamW",
                        "lr": cfg["training"]["learning_rate"],
                        "kwargs": {"weight_decay": cfg["training"]["weight_decay"]},
                    },
                    "scheduler": {
                        "name": "OneCycleLR",
                        "kwargs": {
                            "max_lr": cfg["training"]["learning_rate"],
                            "pct_start": cfg["training"]["warmup_fraction"],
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
                model=model_object,
                loss=loss_config.build(),
                metrics={"batch_top5_acc": TopkAcc(topk=5)},
                lightning_optimizer_config=optimizer,
            )
            resolved_model = {
                "brain_model_config": brain_cfg,
                "downstream_model_wrapper": wrapper_cfg,
            }
            parameters = {"total": n_params, "trainable": n_trainable}
        metadata = loaders["train"].dataset.metadata
        snapshot = {
            "config": cfg,
            "dataset": "nod_eeg",
            "model": model,
            "seed": seed,
            "cache_id": metadata["cache_id"],
            "input_frequency": loaders["train"].dataset.frequency,
            "input_channels": loaders["train"].dataset.channel_names,
            "input_adapter": {
                "resampled_time_samples": loaders["train"].dataset.resampled_time_samples,
                "model_input_time_samples": loaders["train"].dataset.model_input_time_samples,
                "right_zero_padding_samples": loaders["train"].dataset.right_zero_padding_samples,
            },
            "resolved_model": resolved_model,
            "parameters": parameters,
            "training_protocol": "EEGBench historical control: 50 epochs / patience 10",
        }
        write_json(root / "experiment.json", snapshot)
        monitor = cfg["training"]["monitor"]
        checkpoint = ModelCheckpoint(
            root / "checkpoints", filename="best", monitor=monitor, mode="max", save_top_k=1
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
            callbacks=[checkpoint, stopper],
            logger=CSVLogger(str(root), name="logs"),
            num_sanity_val_steps=0,
            log_every_n_steps=1,
            enable_model_summary=False,
            default_root_dir=str(root),
        )
        start = time.perf_counter()
        trainer.fit(module, train_dataloaders=loaders["train"], val_dataloaders=loaders["val"])
        elapsed = time.perf_counter() - start
        if not checkpoint.best_model_path:
            raise RuntimeError("No validation-selected checkpoint was produced")
        best = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=True)
        module.load_state_dict(best["state_dict"], strict=True)
        torch.save({"state_dict": module.state_dict()}, root / "weights.pt")
        predictions, targets, rows = _predict(module, loaders["test"], device)
        metrics = full_retrieval(predictions, targets, rows)
        np.savez(root / "predictions.npz", predictions=predictions.numpy(), targets=targets.numpy())
        write_rows(root / "test_samples.jsonl", rows)
        metrics.update(
            dataset="nod_eeg",
            model=model,
            seed=seed,
            training_seconds=elapsed,
            best_epoch=int(best["epoch"]),
            best_validation=float(checkpoint.best_model_score),
            cache_id=metadata["cache_id"],
        )
        write_json(root / "metrics.json", metrics)
        write_json(root / "status.json", {"status": "complete"})
        return metrics
    except Exception as exc:
        write_json(
            root / "status.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        )
        raise


def check_cache(cfg: dict) -> dict:
    root = cache_root(cfg)
    metadata = read_json(root / "metadata.json")
    rows = read_rows(root / "samples.jsonl")
    for shard in metadata["shards"]:
        path = root / shard["file"]
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        if list(data.shape) != [shard["samples"], *metadata["shape"]]:
            raise ValueError(f"Invalid NOD cache shard: {path}")
    return {"dataset": "nod_eeg", "cache_id": metadata["cache_id"], "splits": validate_rows(rows)}


def summarize(cfg: dict) -> None:
    import pandas as pd

    root = Path(cfg["output_root"])
    scores, missing = ([], [])
    for model in cfg["models"]:
        for seed in cfg["seeds"]:
            directory = run_directory(cfg, model, seed)
            if (
                not (directory / "status.json").exists()
                or read_json(directory / "status.json")["status"] != "complete"
            ):
                missing.append({"model": model, "seed": seed})
            else:
                scores.append(read_json(directory / "metrics.json"))
    if scores:
        table = pd.DataFrame(scores)
        table.to_csv(root / "per_seed.csv", index=False)
        metric = "test/full_retrieval/top5_acc_subject-agg"
        table.groupby("model")[metric].agg(["count", "mean", "std", "sem"]).to_csv(
            root / "per_model.csv"
        )
