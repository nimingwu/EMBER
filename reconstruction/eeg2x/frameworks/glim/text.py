"""GLIM adapter for the EEG2X benchmark.

Supplies a protocol HDF5 data interface for the GLIM network. The HDF5 stores
EEG as ``(channels, time)`` while GLIM consumes ``(time, channels)``; the
conversion happens in :class:`ZuCoH5Dataset`.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import h5py
import numpy as np
import torch
import lightning as L
from torch.utils.data import Dataset, DataLoader, Sampler

from eeg2x.frameworks.eeg2video.core.model_base import BaseModel
from eeg2x.protocol import SEED
from eeg2x.seeding import seed_worker
from eeg2x import roots

log = logging.getLogger(__name__)


def _s(x: Any) -> str:
    return x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x)


def _dataset_prompt(dataset_id: str) -> str:
    """Map an HDF5 ``dataset_id`` to the prompt vocabulary's dataset key.

    The vocabulary holds ``'<UNK>'``, ``'ZuCo1'`` and ``'ZuCo2'``; a dataset
    outside it (Chisco) maps to ``'<UNK>'`` so that PromptEmbedder can index it.
    The prompt is read only when ``use_null_prompt`` is False.
    """
    ds = (dataset_id or "").lower()
    if ds.startswith("zuco1"):
        return "ZuCo1"
    if ds.startswith("zuco2"):
        return "ZuCo2"
    return "<UNK>"


def _input_prefix(dataset_id: str) -> str:
    """Encoder-input prefix for a dataset.

    GLIM phrases the text-model input as the translation instruction
    ``"To English: <sentence>"``, which applies to the English ZuCo corpora; a
    non-English dataset gets no prefix.

    The choice is keyed off the ``dataset_id`` declared in the HDF5 attrs.
    """
    ds = (dataset_id or "").lower()
    if ds.startswith("zuco"):
        return "To English: "
    return ""


class ZuCoH5Dataset(Dataset):
    """Load protocol sentence files.

    For training, each source row is exposed once per target variant. For
    validation/test, one row is exposed and all variants are retained for
    evaluation. The prompt is built from metadata only outside null-prompt mode.
    """

    def __init__(self, h5_dir: str, split: str, expand_targets: bool = True):
        self.split = split
        self.records: List[Dict[str, Any]] = []
        self._h5_handles: Dict[str, h5py.File] = {}
        paths = sorted(Path(h5_dir).glob("*_sentences.h5"))
        paths = [p for p in paths if self._split_from_name(p.name) == split]
        if not paths:
            raise FileNotFoundError(f"No {split} sentence HDF5 files in {h5_dir}")
        target_keys = (
            "lexical simplification (v0)", "lexical simplification (v1)",
            "semantic clarity (v0)", "semantic clarity (v1)",
            "syntax simplification (v0)", "syntax simplification (v1)",
            "naive rewritten", "naive simplified",
        )
        for path in paths:
            with h5py.File(path, "r") as h:
                n = int(h.attrs["n_epochs"])
                data_shape = tuple(h["data"].shape)

                _ds_id = _s(h.attrs.get("dataset_id", h.attrs.get("dataset", "")))
                prefix = _input_prefix(_ds_id)
                ds_prompt = _dataset_prompt(_ds_id)
                sentence = [_s(v) for v in h["sentence_text"][:]]
                raw_input = [_s(v) for v in h.get("raw_input_text", h["sentence_text"])[:]]
                input_text = [_s(v) for v in h.get("input_text", h["sentence_text"])[:]]
                uid = np.asarray(h.get("text_uid", np.arange(n))[:], dtype=np.int64)




                valid_ds = h.get("valid_eeg_samples", h.get("valid_samples", None))
                valid = np.asarray(valid_ds[:] if valid_ds is not None else np.full(n, data_shape[-1]), dtype=np.int64)
                tasks = [_s(v) for v in h.get("task", np.array(["task1"] * n, dtype="S8"))[:]]
                subjects = [_s(v) for v in h.get("subject", np.array([_s(h.attrs["subject_id"])] * n, dtype="S8"))[:]]
                if "target_texts_json" in h:
                    targets = [tuple(json.loads(_s(v))) for v in h["target_texts_json"][:]]
                else:
                    targets = [(sentence[i],) for i in range(n)]
                for i in range(n):
                    all_targets = tuple(str(x) for x in targets[i])
                    variants = all_targets if (split == "train" and expand_targets) else (all_targets[:1] or (sentence[i],))
                    for target_idx, target in enumerate(variants):
                        self.records.append({
                            "h5_path": str(path), "h5_index": int(i),
                            "n_channels": int(data_shape[1]), "n_times": int(data_shape[2]),
                            "valid": int(max(0, min(valid[i], data_shape[-1]))),
                            "input text": f"{prefix}{input_text[i]}",
                            "raw input text": raw_input[i],
                            "target text": str(target),
                            "all target texts": all_targets or (sentence[i],),
                            "text uid": int(uid[i]), "subject": subjects[i], "task": tasks[i],


                            "prompt": ("<TSR>" if tasks[i] == "task3" else "<NR>",
                                       ds_prompt, subjects[i]),
                            "sentiment label": "nan", "relation label": "nan", "raw task key": tasks[i],
                            "target index": target_idx, "source file": path.name, "source index": i,
                            "sample id": f"{path.stem}_sent-{i:04d}",
                        })
        log.info("Loaded %s %s records", len(self.records), split)

    @staticmethod
    def _split_from_name(name: str) -> str:
        if "_train_" in name: return "train"
        if "_val_" in name: return "val"
        if "_test_" in name: return "test"
        return "unspecified"

    def __len__(self) -> int: return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.records[idx]



        path = r["h5_path"]
        h = self._h5_handles.get(path)
        if h is None:
            h = h5py.File(path, "r", swmr=True)
            self._h5_handles[path] = h
        eeg = np.asarray(h["data"][r["h5_index"]].T, dtype=np.float32)
        l = eeg.shape[0]
        m = np.zeros(l, dtype=np.int8); m[: r["valid"]] = 1
        return {"eeg": torch.from_numpy(eeg), "mask": torch.from_numpy(m),
                "sample id": r["sample id"],
                "prompt": r["prompt"], "text uid": r["text uid"],
                "input text": r["input text"], "target text": r["target text"],
                "sentiment label": r["sentiment label"], "relation label": r["relation label"],
                "raw task key": r["raw task key"], "raw input text": r["raw input text"],
                "all target texts": r["all target texts"]}


class UniqueTextBatchSampler(Sampler[List[int]]):
    """Deterministic GLIM-style batches with unique text IDs per batch."""
    def __init__(self, dataset: ZuCoH5Dataset, batch_size: int, shuffle: bool, drop_last: bool = True, seed: int = SEED):
        self.dataset, self.batch_size, self.shuffle, self.drop_last, self.seed = dataset, int(batch_size), shuffle, drop_last, int(seed)
        self.epoch = 0; self._n = self._estimate_len()

    def _make(self, epoch: int) -> List[List[int]]:
        g = torch.Generator().manual_seed(self.seed + epoch)
        idx = torch.randperm(len(self.dataset), generator=g).tolist() if self.shuffle else list(range(len(self.dataset)))
        batches: List[List[int]] = []



        buckets: Dict[int, List[int]] = {}
        order: List[int] = []
        for i in idx:
            uid = self.dataset.records[i]["text uid"]
            if uid not in buckets: buckets[uid] = []; order.append(uid)
            buckets[uid].append(i)
        positions = {u: 0 for u in order}
        active = order
        while active:
            take = active[: self.batch_size]
            if len(take) < self.batch_size and self.drop_last: break
            batches.append([buckets[u][positions[u]] for u in take])
            next_active = active[self.batch_size:]
            for u in take:
                positions[u] += 1
                if positions[u] < len(buckets[u]): next_active.append(u)
            active = next_active
        return batches

    def _estimate_len(self) -> int:
        return max(1, len(self._make(0)))

    def _rank_world(self) -> tuple:
        """(rank, world_size), or (0, 1) outside distributed training.

        The Trainer sets ``use_distributed_sampler=False``, so this sampler
        shards its batch list across ranks itself.
        """
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
        return 0, 1

    def __len__(self) -> int:
        rank, world = self._rank_world()
        if world <= 1:
            return self._n

        return (self._n + world - 1) // world

    def __iter__(self) -> Iterator[List[int]]:
        batches = self._make(self.epoch); self.epoch += 1
        if len(batches) < self._n and batches:
            batches = (batches * ((self._n + len(batches) - 1) // len(batches)))[: self._n]
        batches = batches[: self._n]





        rank, world = self._rank_world()
        if world > 1:










            shard = batches[rank::world]
            per_rank = (len(batches) + world - 1) // world
            if shard and len(shard) < per_rank:
                shard = (shard * ((per_rank + len(shard) - 1) // len(shard)))[:per_rank]
            batches = shard
        yield from batches


class ZuCoH5DataModule(L.LightningDataModule):
    """LightningDataModule-compatible wrapper around protocol HDF5."""
    def __init__(self, h5_dir: str, bsz_train: int = 72, bsz_val: int = 24, bsz_test: int = 24,
                 num_workers: int = 0, expand_targets_train: bool = True):
        super().__init__()
        self.h5_dir, self.bsz_train, self.bsz_val, self.bsz_test, self.num_workers = h5_dir, bsz_train, bsz_val, bsz_test, num_workers



        self.expand_targets_train = bool(expand_targets_train)

    def setup(self, stage: Optional[str] = None):
        if stage in (None, "fit"):
            self.train_set = ZuCoH5Dataset(self.h5_dir, "train",
                                           expand_targets=self.expand_targets_train)
            self.val_set = ZuCoH5Dataset(self.h5_dir, "val", expand_targets=False); self.n_target_text = 8
        if stage in (None, "test"):
            self.test_set = ZuCoH5Dataset(self.h5_dir, "test", expand_targets=False); self.n_target_text = 8

    def train_dataloader(self):
        return DataLoader(self.train_set, batch_sampler=UniqueTextBatchSampler(self.train_set, self.bsz_train, True, seed=SEED), num_workers=self.num_workers, pin_memory=True, worker_init_fn=seed_worker)
    def val_dataloader(self):
        return DataLoader(self.val_set, batch_sampler=UniqueTextBatchSampler(self.val_set, self.bsz_val, False, seed=SEED), num_workers=self.num_workers, pin_memory=True, worker_init_fn=seed_worker)
    def test_dataloader(self):
        return DataLoader(self.test_set, batch_sampler=UniqueTextBatchSampler(self.test_set, self.bsz_test, False, seed=SEED), num_workers=self.num_workers, pin_memory=True, worker_init_fn=seed_worker)


class GLIMOnlyEEGV2(BaseModel):
    """Benchmark-facing GLIM null-prompt model."""
    def __init__(self, **kwargs): self.config = dict(kwargs); self.net = None

    def _make_net(self):
        from .core.glim import GLIM
        cfg = {"input_eeg_len": 1280, "hidden_eeg_len": 96, "input_text_len": 96, "tgt_text_len": 64,
               "input_dim": 128, "hidden_dim": 256, "embed_dim": 1024, "text_model_id": "google/flan-t5-large",
               "model_cache_dir": str(roots.hf_cache()), "local_files_only": True, "use_null_prompt": True,
               "results_dir": "./outputs/glim_only_eeg_v2", "prompt_nums": (3, 3, 31), "prompt_dropout_probs": (0., 1., 1.),
               "evaluate_prompt_embed": "src", "n_in_blocks": 6, "n_out_blocks": 6, "in_temporal_modulate": True,
               "out_is_causal": True, "prompt_tuning_len": 0, "num_heads": 8, "mlp_ratio": 4, "dropout": 0.,
               "clip_loss_weight": .5, "commitment_loss_weight": 0., "commitment_loss_key": "mse", "use_y_mask": False,
               "bsz_train": 72, "bsz_val": 24, "lr": 1e-4, "weight_decay": 0, "full_val_interval": 10, "bs_retrieval": 24}
        cfg.update(self.config); return GLIM(**cfg)

    def load(self, config=None):
        if isinstance(config, str): config = {"checkpoint": config}
        if config: self.config.update(config)
        self.net = self._make_net(); ckpt = self.config.get("checkpoint")
        if ckpt:
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            missing, unexpected = self.net.load_state_dict(state.get("state_dict", state), strict=False)
            log.info("Loaded GLIM checkpoint %s (missing=%d unexpected=%d)", ckpt, len(missing), len(unexpected))
        self.net.eval()

    def generate(self, inputs: List[Any]) -> List[Dict[str, Any]]:
        raise RuntimeError("Use run_glim_benchmark.py for batched generation; it preserves GLIM masks and metrics.")
    def train(self, config=None):
        raise RuntimeError("Use run_glim_benchmark.py --mode train for the complete Lightning protocol.")
    def unload(self):
        self.net = None
        if torch.cuda.is_available(): torch.cuda.empty_cache()


class GLIMFull(BaseModel):
    """Benchmark-facing full GLIM — domain prompts ENABLED.

    Sets ``use_null_prompt=False`` and ``prompt_dropout_probs=(0, 0, 0)`` so that
    task, dataset and subject prompts are read from the sample and fed through
    PromptEmbedder. The EEG encoder, Q-aligner, frozen LM and loss weights are
    shared with the null-prompt skeleton.

    Requires the HDF5 to carry per-sample ``task`` / ``subject`` and a
    ``dataset_id`` attr the prompt vocabulary can resolve; ``ZuCoH5Dataset``
    builds the (task, dataset, subject) tuple from those.
    """

    def __init__(self, **kwargs): self.config = dict(kwargs); self.net = None

    def _make_net(self):
        from .core.glim import GLIM
        cfg = {"input_eeg_len": 1280, "hidden_eeg_len": 96, "input_text_len": 96, "tgt_text_len": 64,
               "input_dim": 128, "hidden_dim": 256, "embed_dim": 1024, "text_model_id": "google/flan-t5-large",
               "model_cache_dir": str(roots.hf_cache()), "local_files_only": True,

               "use_null_prompt": False,
               "prompt_dropout_probs": (0., 0., 0.),

               "results_dir": "./outputs/glim_full", "prompt_nums": (3, 3, 31),
               "evaluate_prompt_embed": "src", "n_in_blocks": 6, "n_out_blocks": 6, "in_temporal_modulate": True,
               "out_is_causal": True, "prompt_tuning_len": 0, "num_heads": 8, "mlp_ratio": 4, "dropout": 0.,
               "clip_loss_weight": .5, "commitment_loss_weight": 0., "commitment_loss_key": "mse", "use_y_mask": False,
               "bsz_train": 72, "bsz_val": 24, "lr": 1e-4, "weight_decay": 0, "full_val_interval": 10, "bs_retrieval": 24}
        cfg.update(self.config); return GLIM(**cfg)

    def load(self, config=None):
        if isinstance(config, str): config = {"checkpoint": config}
        if config: self.config.update(config)
        self.net = self._make_net(); ckpt = self.config.get("checkpoint")
        if ckpt:
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            missing, unexpected = self.net.load_state_dict(state.get("state_dict", state), strict=False)
            log.info("Loaded GLIM checkpoint %s (missing=%d unexpected=%d)", ckpt, len(missing), len(unexpected))
        self.net.eval()

    def generate(self, inputs: List[Any]) -> List[Dict[str, Any]]:
        raise RuntimeError("Use run_glim_full.py for batched generation; it preserves GLIM masks and metrics.")
    def train(self, config=None):
        raise RuntimeError("Use run_glim_full.py --mode train for the complete Lightning protocol.")
    def unload(self):
        self.net = None
        if torch.cuda.is_available(): torch.cuda.empty_cache()


__all__ = ["GLIMOnlyEEGV2", "GLIMFull", "ZuCoH5Dataset", "ZuCoH5DataModule", "UniqueTextBatchSampler"]
