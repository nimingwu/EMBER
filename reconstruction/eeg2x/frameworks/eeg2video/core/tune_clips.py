"""Clip-identity deduplication for the Tune-A-Video fine-tune's training set.

The benchmark manifests are indexed by trial, so a dataset that shows each
stimulus to several trials hands the trainer the same (frames, caption) pair
once per showing. Repeated rows are byte-identical down to the caption, so
dropping them removes no information.

:func:`distinct_clip_indices` returns the first occurrence of each distinct
(frames, caption) pair, in manifest order, so callers keep their existing
indexing by adding one indirection. ``EEG2VIDEO_TUNE_DEDUP=0`` disables the
filter.
"""

from __future__ import annotations

import hashlib
import os
from typing import Sequence

import numpy as np



DEDUP_ENV = "EEG2VIDEO_TUNE_DEDUP"


def dedup_enabled() -> bool:
    return os.environ.get(DEDUP_ENV, "1").strip() not in ("0", "false", "no")


def distinct_clip_indices(
    frames: np.ndarray,
    captions: Sequence[str],
    *,
    label: str = "Tune-A-Video",
) -> np.ndarray:
    """Indices of the first occurrence of each distinct (frames, caption) pair.

    The key is the clip's content -- the frame bytes the trainer will read plus
    the caption it will be conditioned on -- so identity is content-based.

    ``frames`` may be a ``np.load(..., mmap_mode="r")`` handle; rows are read
    one at a time.
    """

    if len(frames) < len(captions):
        raise ValueError(
            f"frames has {len(frames)} rows but there are {len(captions)} "
            "captions; the two must line up one-to-one"
        )
    if not dedup_enabled():
        print(
            f"{label}: dedup disabled ({DEDUP_ENV}=0), training on all "
            f"{len(captions)} rows",
            flush=True,
        )
        return np.arange(len(captions), dtype=np.int64)

    seen: set[bytes] = set()
    keep: list[int] = []
    for index, caption in enumerate(captions):
        digest = hashlib.blake2b(
            np.ascontiguousarray(frames[index]).tobytes(), digest_size=16)
        digest.update(str(caption).encode("utf-8"))
        key = digest.digest()
        if key in seen:
            continue
        seen.add(key)
        keep.append(index)

    kept = np.asarray(keep, dtype=np.int64)
    if not len(kept):
        raise ValueError("deduplication kept no training clips")
    print(
        f"{label}: {len(captions)} training rows -> {len(kept)} distinct clips "
        f"({len(captions) / len(kept):.2f}x redundancy removed; "
        f"set {DEDUP_ENV}=0 to keep the originals)",
        flush=True,
    )
    return kept
