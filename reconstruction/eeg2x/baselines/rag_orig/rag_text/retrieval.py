"""Vector retrieval: top-k training-set sentence embeddings.

The index holds training-set rows and stores the source fingerprint alongside them;
``build()`` populates it from training-split rows.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

INDEX_EMBEDS = "train_embeds.npy"
INDEX_ITEMS = "items.json"


@dataclass
class RetrievalHit:
    sample_id: str
    text: str
    score: float


class RetrievalIndex:
    """Sentence-embedding library of the training set (cosine retrieval)."""

    def __init__(self, embeds: np.ndarray, sample_ids: Sequence[str],
                 texts: Sequence[str], source_fingerprint: Optional[str] = None):
        if len(embeds) != len(sample_ids) or len(embeds) != len(texts):
            raise ValueError(
                f"index length mismatch: embeds={len(embeds)} ids={len(sample_ids)} texts={len(texts)}")
        e = np.asarray(embeds, dtype=np.float32)

        norms = np.linalg.norm(e, axis=1, keepdims=True)
        e = e / np.clip(norms, 1e-8, None)
        self.embeds = e
        self.sample_ids = [str(s) for s in sample_ids]
        self.texts = [str(t) for t in texts]
        self.source_fingerprint = source_fingerprint

    def __len__(self) -> int:
        return len(self.sample_ids)

    @classmethod
    def build(cls, embeds: np.ndarray, sample_ids: Sequence[str], texts: Sequence[str],
              source_fingerprint: Optional[str] = None) -> "RetrievalIndex":
        return cls(embeds, sample_ids, texts, source_fingerprint)


    def topk(self, queries, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """queries: (Q, D) tensor/ndarray -> (scores (Q,k), indices (Q,k)), in descending
        score order."""
        q = torch.as_tensor(queries, dtype=torch.float32)
        if q.dim() == 1:
            q = q.unsqueeze(0)
        if q.shape[1] != self.embeds.shape[1]:
            raise ValueError(f"query dimension {q.shape[1]} != index dimension {self.embeds.shape[1]}")
        k = min(int(k), len(self))
        e = torch.from_numpy(self.embeds)
        sims = F.normalize(q, dim=-1) @ e.T
        scores, idx = sims.topk(k, dim=-1)
        return scores.numpy(), idx.numpy()

    def search(self, queries, k: int) -> List[List[RetrievalHit]]:
        scores, idx = self.topk(queries, k)
        return [[RetrievalHit(self.sample_ids[j], self.texts[j], float(s))
                 for s, j in zip(row_s, row_i)]
                for row_s, row_i in zip(scores, idx)]


    def save(self, directory: str | Path) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / INDEX_EMBEDS, self.embeds)
        (d / INDEX_ITEMS).write_text(json.dumps(
            {"sample_ids": self.sample_ids, "texts": self.texts,
             "source_fingerprint": self.source_fingerprint,
             "n": len(self), "dim": int(self.embeds.shape[1])},
            ensure_ascii=False, indent=2), encoding="utf-8")
        return d

    @classmethod
    def load(cls, directory: str | Path) -> "RetrievalIndex":
        d = Path(directory)
        meta_path, emb_path = d / INDEX_ITEMS, d / INDEX_EMBEDS
        if not meta_path.exists() or not emb_path.exists():
            raise FileNotFoundError(
                f"✗ no retrieval index in {d} (need {INDEX_ITEMS} + {INDEX_EMBEDS}). "
                "first build it with run_rag_text.py --mode index")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        embeds = np.load(emb_path)
        if len(embeds) != meta["n"]:
            raise ValueError(f"✗ corrupted index: embeds have {len(embeds)} rows, meta says {meta['n']} rows")
        return cls(embeds, meta["sample_ids"], meta["texts"],
                   meta.get("source_fingerprint"))


def index_dir_of(run_dir: str | Path) -> Path:
    """The index always lives under `index/` in the run directory; the inference side
    derives it from the checkpoint path."""
    return Path(run_dir) / "index"


__all__ = ["RetrievalIndex", "RetrievalHit", "index_dir_of", "INDEX_EMBEDS", "INDEX_ITEMS"]
