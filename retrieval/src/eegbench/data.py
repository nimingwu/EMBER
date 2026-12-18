"""Memory-mapped EEG caches adapted to NeuralBench's batch/model-factory interface."""

from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from scipy.signal import resample
from torch.utils.data import DataLoader, Dataset
from .config import FOUNDATION_MODELS, eeg_cache_path
from .io import read_json, read_rows
from .shard_cache import ShardCache
from .splits import validate_splits

MODEL_RATES = {"labram": 200, "reve": 200, "luna": 256}
MODEL_PATCH_SIZES = {"reve": 200}


@dataclass
class RetrievalBatch:
    """Minimal Batch protocol consumed by upstream BrainModule and model_factory."""

    data: dict[str, torch.Tensor]
    rows: list[dict]

    def to(self, device, **kwargs):
        return RetrievalBatch({k: v.to(device, **kwargs) for k, v in self.data.items()}, self.rows)


def collate(samples):
    tensors, rows = zip(*samples)
    return RetrievalBatch(
        {key: torch.stack([item[key] for item in tensors]) for key in tensors[0]}, list(rows)
    )


class RetrievalDataset(Dataset):
    def __init__(self, root: Path, phase: str, model: str, cache_options=None):
        self.root = root
        self.metadata = read_json(root / "metadata.json")
        all_rows = read_rows(root / "samples.jsonl")
        validate_splits(all_rows, self.metadata.get("split_policy", "stimulus_disjoint"))
        self.rows = [row for row in all_rows if row["split"] == phase]
        self.subject_ids = {s: i for i, s in enumerate(sorted({r["subject"] for r in all_rows}))}
        self.target_root = (root / self.metadata.get("target_cache_relative", ".")).resolve()
        target_metadata = read_json(self.target_root / "metadata.json")
        if target_metadata["cache_id"] != self.metadata.get(
            "target_cache_id", self.metadata["cache_id"]
        ):
            raise ValueError("Foundation target cache identity changed")
        embedding_meta = read_json(self.target_root / "embeddings.json")
        if embedding_meta["dataset_cache_id"] != target_metadata["cache_id"]:
            raise ValueError("Embeddings were produced for a different EEG cache")
        self.target_indices = {uid: i for i, uid in enumerate(embedding_meta["target_ids"])}
        if set(self.target_indices) != {r["target_id"] for r in all_rows}:
            raise ValueError("EEG and embedding target IDs differ")
        self.embeddings = np.load(
            self.target_root / "embeddings.npy", mmap_mode="r", allow_pickle=False
        )
        self.model = model
        self.frequency = MODEL_RATES.get(model, self.metadata["frequency"])
        resampled_samples = round(
            self.metadata["shape"][-1] * self.frequency / self.metadata["frequency"]
        )
        self.model_input_time_samples = max(resampled_samples, MODEL_PATCH_SIZES.get(model, 0))
        self.right_zero_padding_samples = self.model_input_time_samples - resampled_samples
        if "foundation_model" in self.metadata and (
            self.metadata["foundation_model"] != model
            or self.frequency != self.metadata["frequency"]
        ):
            raise ValueError("Foundation cache model or native sampling rate mismatch")
        self.n_channels = (
            self.metadata["valid_channels"]
            if model in FOUNDATION_MODELS
            else self.metadata["shape"][0]
        )
        self.channel_names = self.metadata["channel_names"][: self.n_channels]
        self.positions = torch.tensor(
            self.metadata["channel_positions"][: self.n_channels], dtype=torch.float32
        )
        if model != "luna":
            n_real = self.metadata["valid_channels"]
            real = self.positions[:n_real]
            low = real.amin(dim=0)
            span = real.amax(dim=0) - low
            span[span == 0] = 1
            self.positions[:n_real] = (real - low) / span
            self.positions[n_real:] = -0.1
        self.extractors = {
            "neuro": SimpleNamespace(
                frequency=float(self.frequency), _channels=dict.fromkeys(self.channel_names)
            )
        }
        self.cache_options = cache_options or {}
        self._shards = None
        self._cache_pid = None

    def __len__(self):
        return len(self.rows)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_shards"] = None
        state["_cache_pid"] = None
        state["embeddings"] = None
        return state

    def __getitem__(self, index):
        row = self.rows[index]
        filename = row["shard"]
        if self._shards is None or self._cache_pid != os.getpid():
            if self._shards is not None:
                self._shards.close()
            self._shards = ShardCache(**self.cache_options)
            self._cache_pid = os.getpid()
        eeg = self._shards.read(self.root / filename, row["row"], self.n_channels)
        length = row["valid_length"]
        source_rate = self.metadata["frequency"]
        if self.frequency != source_rate:
            new_length = round(length * self.frequency / source_rate)
            new_total = round(eeg.shape[-1] * self.frequency / source_rate)
            adapted = np.zeros((self.n_channels, new_total), dtype=np.float32)
            adapted[:, :new_length] = resample(eeg[:, :length], new_length, axis=-1)
            eeg, length = (adapted, new_length)
        if self.metadata.get("input_protocol") == "neuralbench_amplitude_v1":
            from .input_processing import normalise

            eeg = np.array(eeg, copy=True)
            eeg[:, :length] = normalise(
                eeg[:, :length],
                self.model,
                self.metadata["recording_normalizers"][row["recording_id"]],
            )
        if eeg.shape[-1] < self.model_input_time_samples:
            eeg = np.pad(eeg, ((0, 0), (0, self.model_input_time_samples - eeg.shape[-1])))
        if eeg.shape[-1] != self.model_input_time_samples:
            raise ValueError(
                f"{self.model} input has {eeg.shape[-1]} samples; expected {self.model_input_time_samples}"
            )
        mask = np.arange(eeg.shape[-1]) < length
        if self.embeddings is None:
            self.embeddings = np.load(
                self.target_root / "embeddings.npy", mmap_mode="r", allow_pickle=False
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


def make_loaders(cfg: dict, dataset: str, model: str):
    params = cfg["training"]
    batch_size = params.get("model_batch_sizes", {}).get(model, params["batch_size"])
    loaders = {}
    for phase in ("train", "val", "test"):
        ds = RetrievalDataset(
            eeg_cache_path(cfg, dataset, model), phase, model, params.get("shard_cache")
        )
        generator = torch.Generator().manual_seed(params["data_seed"])
        loaders[phase] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=phase == "train",
            drop_last=False,
            num_workers=params["workers"],
            collate_fn=collate,
            generator=generator,
            persistent_workers=params["workers"] > 0,
        )
    return loaders
