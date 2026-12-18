"""Training target: encode each row's ``sentence_text`` with ``all-mpnet-base-v2``.

The target representation is the sentence embedding of ``all-mpnet-base-v2``
(Sentence Transformers); the encoder learns cosine alignment into that space. SemKey's
embedding metric (``metrics/semkey_metrics.py::_get_sbert``) uses the same model, so
evaluation and training targets share one embedding space.

Row order follows ``ZuCoH5Dataset`` exactly: this module instantiates that dataset and
iterates its ``records``, reading ``sentence_text`` back by ``(h5_path, h5_index)``, so
the target array stays aligned with the dataset's ordering and filtering rules.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np

log = logging.getLogger(__name__)

SBERT_MODEL = "all-mpnet-base-v2"


def _fingerprint(h5_dir: str, split: str, model_name: str, n_rows: int) -> str:
    """Cache key: directory, shard list (name and row count), sentence-embedding model
    and total rows."""
    paths = sorted(p.name for p in Path(h5_dir).glob("*_sentences.h5")
                   if f"_{split}_" in p.name)
    blob = json.dumps({"dir": str(Path(h5_dir).resolve()), "split": split,
                       "files": paths, "model": model_name, "n_rows": n_rows},
                      sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _read_sentence_texts(records: List[Dict]) -> List[str]:
    """Read the h5 `sentence_text` back in dataset-records order (= the GT field used by
    evaluation)."""
    handles: Dict[str, h5py.File] = {}
    out: List[str] = []
    try:
        for r in records:
            path = r["h5_path"]
            h = handles.get(path)
            if h is None:
                h = h5py.File(path, "r", swmr=True)
                handles[path] = h
            v = h["sentence_text"][r["h5_index"]]
            out.append(v.decode("utf-8") if isinstance(v, bytes) else str(v))
    finally:
        for h in handles.values():
            h.close()
    return out


def build_targets(h5_dir: str, split: str, cache_dir: str | Path,
                  model_name: str = SBERT_MODEL, device: str = "cpu",
                  force: bool = False) -> Dict[str, object]:
    """Return {embeds (n, dim) float32 L2-normalized, texts, sample_ids, fingerprint,
    cached}.

    Results are cached at ``<cache_dir>/targets/{split}_{fingerprint}.npz``; a cache hit
    is read back directly.
    """
    from eeg2x.frameworks.glim.text import ZuCoH5Dataset

    ds = ZuCoH5Dataset(h5_dir, split, expand_targets=False)
    texts = _read_sentence_texts(ds.records)
    sids = [r["sample id"] for r in ds.records]
    if len(texts) != len(ds):
        raise SystemExit(
            f"✗ target rows {len(texts)} != dataset rows {len(ds)} -- "
            "the target array would go out of sync with the EEG, refusing to continue")
    fp = _fingerprint(h5_dir, split, model_name, len(texts))

    cache_dir = Path(cache_dir) / "targets"
    cache_dir.mkdir(parents=True, exist_ok=True)


    emb_path = cache_dir / f"{split}_{fp}.npz"
    meta_path = cache_dir / f"{split}_{fp}.json"
    if emb_path.exists() and meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cached_texts = [str(x) for x in meta["texts"]]
        if cached_texts != texts:
            raise SystemExit(
                f"✗ the texts cached in {meta_path} do not match the current data, recompute with --force-targets")
        with np.load(emb_path, allow_pickle=False) as d:
            embeds = d["embeds"]
        log.info("Loaded cached SBERT targets from %s", emb_path)
        return {"embeds": embeds, "texts": texts, "sample_ids": sids,
                "fingerprint": fp, "cached": True}


    from eeg2x.metrics.semkey_metrics import _get_sbert

    model = _get_sbert(model_name, device=device)
    embeds = model.encode(texts, batch_size=64, convert_to_tensor=True,
                          show_progress_bar=False, normalize_embeddings=True)
    embeds = embeds.detach().cpu().numpy().astype(np.float32)
    if embeds.shape != (len(texts), 768):
        raise SystemExit(f"✗ unexpected sentence-embedding shape {embeds.shape}, expected ({len(texts)}, 768)")
    np.savez(emb_path, embeds=embeds)
    meta_path.write_text(json.dumps(
        {"texts": texts, "sample_ids": sids, "model": model_name,
         "fingerprint": fp, "split": split, "n": len(texts)}, ensure_ascii=False),
        encoding="utf-8")
    log.info("Built %d SBERT targets (%s) -> %s", len(texts), model_name, emb_path)
    return {"embeds": embeds, "texts": texts, "sample_ids": sids,
            "fingerprint": fp, "cached": False}


__all__ = ["build_targets", "SBERT_MODEL"]
