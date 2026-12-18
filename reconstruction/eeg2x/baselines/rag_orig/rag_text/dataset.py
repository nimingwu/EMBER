"""Data layer of the RAG baseline: protocol h5 plus sentence-embedding targets.

Splits, row order and ``sample id`` come from ``ZuCoH5Dataset``; this layer adds two
behaviours:

1. **Transpose**: the protocol dataset delivers ``(T, C)`` and this baseline's encoder
   expects ``(C, T)`` (the ``EEGChannelNetEncoder`` contract); the transpose happens in
   ``__getitem__`` so that collate yields ``(B, C, T)``.
2. **Attach targets**: attach the sentence embedding from ``build_targets()`` by row
   number under the key ``target_embed``.

``expand_targets`` is fixed to False: the target here is the whole-sentence embedding
that the cosine-alignment loss consumes.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader, Dataset

from eeg2x.frameworks.glim.text import UniqueTextBatchSampler, ZuCoH5Dataset
from eeg2x.protocol import SEED
from eeg2x.seeding import seed_worker


class RAGDataset(Dataset):
    """A thin wrapper around the protocol h5: transpose eeg to (C,T) and optionally
    attach sentence-embedding targets."""

    def __init__(self, h5_dir: str, split: str,
                 targets: Optional[Dict[str, Any]] = None):
        self.split = split
        self.base = ZuCoH5Dataset(h5_dir, split, expand_targets=False)
        self.embeds = None if targets is None else targets["embeds"]
        if self.embeds is not None and len(self.embeds) != len(self.base):
            raise SystemExit(
                f"✗ {split}: targets have {len(self.embeds)} rows != dataset {len(self.base)} rows; "
                "misalignment would silently train garbage, refusing to continue")


    @property
    def records(self):
        return self.base.records

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = dict(self.base[idx])
        item["eeg"] = item["eeg"].transpose(0, 1).contiguous()
        if self.embeds is not None:
            item["target_embed"] = torch.from_numpy(self.embeds[idx])
        item["__row__"] = idx
        return item


class RAGDataModule:
    """Loader factory for the RAG datasets: each training row is one sentence and
    carries a sentence-embedding target.

    ``train_dataloader()`` and ``val_dataloader()`` feed
    ``Trainer.fit(train_dataloaders=..., val_dataloaders=...)`` directly.
    """

    def __init__(self, h5_dir: str, train_targets: Optional[Dict[str, Any]] = None,
                 val_targets: Optional[Dict[str, Any]] = None,
                 bsz_train: int = 32, bsz_val: int = 24, bsz_test: int = 24,
                 num_workers: int = 2):
        self.h5_dir = h5_dir
        self.bsz_train, self.bsz_val, self.bsz_test = bsz_train, bsz_val, bsz_test
        self.num_workers = num_workers
        self._train = None
        self._val = None
        self._test = None
        self._targets = train_targets


        self._val_targets = val_targets

    def setup(self, stage: str = "fit") -> None:
        if stage in ("fit", None):
            self._train = RAGDataset(self.h5_dir, "train", self._targets)
            self._val = RAGDataset(self.h5_dir, "val", self._val_targets)
        if stage in ("test", None):
            self._test = RAGDataset(self.h5_dir, "test", None)

    def _loader(self, ds: RAGDataset, bsz: int, shuffle: bool) -> DataLoader:
        return DataLoader(
            ds, batch_sampler=UniqueTextBatchSampler(ds, bsz, shuffle, seed=SEED),
            num_workers=self.num_workers, pin_memory=True, worker_init_fn=seed_worker)

    def train_dataloader(self) -> DataLoader:
        if self._train is None:
            self.setup("fit")
        return self._loader(self._train, self.bsz_train, True)

    def val_dataloader(self) -> DataLoader:
        if self._val is None:
            self.setup("fit")
        return self._loader(self._val, self.bsz_val, False)

    def test_dataloader(self) -> DataLoader:
        if self._test is None:
            self.setup("test")
        return self._loader(self._test, self.bsz_test, False)


__all__ = ["RAGDataset", "RAGDataModule"]
