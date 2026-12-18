"""Dataset / DataModule for word-level features layered on the protocol h5.

The protocol h5 files decide row order, splits, text and sample id, while the
word-level band features arrive as a side-car ``.npz`` produced by
``prepare_eegtotext_words.py``, so sample ids line up with the evaluation side.

Row-order alignment: the npz stores features in "filename sort + row number"
order, and the same rule maps ``(h5 file, row number)`` to a global row here.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from eeg2x.frameworks.glim.text import ZuCoH5Dataset, UniqueTextBatchSampler
from eeg2x.seeding import seed_worker
from eeg2x.protocol import SEED


class WordFeatureDataset(Dataset):
    """Rows of the protocol h5 plus the side-car word-level features."""

    def __init__(self, h5_dir: str, features_npz: str, split: str,
                 expand_targets: bool = True):
        self.base = ZuCoH5Dataset(h5_dir, split, expand_targets=expand_targets)
        data = np.load(features_npz)
        self.features, self.fmask = data["features"], data["mask"]




        row_of, n = {}, 0
        for path in sorted(Path(h5_dir).glob("*_sentences.h5")):
            with h5py.File(path, "r") as h:
                cnt = int(h.attrs["n_epochs"])
            for i in range(cnt):
                row_of[(str(path), i)] = n + i
            n += cnt
        self.row_of = row_of
        if n != self.features.shape[0]:
            raise SystemExit(
                f"✗ word-level features have {self.features.shape[0]} rows, but {h5_dir} has {n} rows; "
                f"confirm the npz was generated from the same source branch (prepare_eegtotext_words.py)")

        self.row_index = [row_of[(r["h5_path"], r["h5_index"])] for r in self.base.records]
        if len(set(self.row_index)) > n:
            raise SystemExit("✗ row-number mapping is broken (beyond the number of feature rows)")




        keep = [i for i, r in enumerate(self.row_index) if int(self.fmask[r].sum()) > 0]
        self.dropped_rows = len(self.row_index) - len(keep)
        if self.dropped_rows:
            print(f"[WordFeatureDataset] {split}: skipping {self.dropped_rows} records without word-level features"
                  f" ({self.dropped_rows / max(1, len(self.row_index)):.2%})", flush=True)
        if self.dropped_rows:
            self.base.records = [self.base.records[i] for i in keep]
            self.row_index = [self.row_index[i] for i in keep]

    @property
    def records(self):
        """Records read by `UniqueTextBatchSampler` through ``records[i]["text uid"]``;
        returns the filtered list."""
        return self.base.records

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        out = dict(self.base[idx])
        row = self.row_index[idx]
        out["eeg"] = torch.from_numpy(self.features[row])
        out["mask"] = torch.from_numpy(self.fmask[row].astype(np.int8))
        out["__row__"] = row
        return out


class WordFeatureDataModule(L.LightningDataModule):
    """LightningDataModule building the word-feature train, val and test datasets."""

    def __init__(self, h5_dir: str, features_npz: str, bsz_train: int = 32,
                 bsz_val: int = 24, bsz_test: int = 24, num_workers: int = 0):
        super().__init__()
        self.h5_dir, self.features_npz = h5_dir, features_npz
        self.bsz_train, self.bsz_val, self.bsz_test = bsz_train, bsz_val, bsz_test
        self.num_workers = num_workers

    def setup(self, stage: str | None = None):
        if stage in (None, "fit"):
            self.train_set = WordFeatureDataset(self.h5_dir, self.features_npz, "train")
            self.val_set = WordFeatureDataset(self.h5_dir, self.features_npz, "val",
                                              expand_targets=False)
        if stage in (None, "test"):
            self.test_set = WordFeatureDataset(self.h5_dir, self.features_npz, "test",
                                               expand_targets=False)

    def _loader(self, ds, bsz, shuffle):
        return DataLoader(ds, batch_sampler=UniqueTextBatchSampler(ds, bsz, shuffle,
                                                                   seed=SEED),
                          num_workers=self.num_workers, pin_memory=True,
                          worker_init_fn=seed_worker)

    def train_dataloader(self):
        return self._loader(self.train_set, self.bsz_train, True)

    def val_dataloader(self):
        return self._loader(self.val_set, self.bsz_val, False)

    def test_dataloader(self):
        return self._loader(self.test_set, self.bsz_test, False)
