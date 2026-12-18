"""
Retrieval rank metrics for retrieval tasks.

The rank family reduces the 1-based position of each query's ground-truth
candidate in the model's ranked list: median, mean or standard deviation.

A query whose ground truth is missing scores ``len(ranked)``, i.e. worse than
every listed candidate.

With ``subject_agg=True`` and per-sample ``subject_ids`` passed to
``batch_compute``, values are reduced per subject first and then
macro-averaged across subjects.
"""

from __future__ import annotations

import numpy as np
from typing import Any, List, Optional

from .base import Metric


class RetrievalRank(Metric):
    """Retrieval rank with median / mean / std reduction.

    Parameters
    ----------
    reduction : str  ("median" | "mean" | "std")
    subject_agg : bool  (default False) — per-subject macro-average
    """

    _REDUCTIONS = ("median", "mean", "std")

    def __init__(self, reduction: str = "median", subject_agg: bool = False):
        if reduction not in self._REDUCTIONS:
            raise ValueError(f"reduction must be one of {self._REDUCTIONS}")
        self.reduction = reduction
        self.subject_agg = subject_agg
        self._name = f"{reduction}_retrieval_rank"

    @property
    def name(self) -> str:
        return self._name

    @property
    def applicable(self) -> List[str]:

        return ["image_retrieval"]


    def _rank(self, ranked: List[Any], correct: Any,
              pool_size: Optional[int] = None) -> int:
        """1-based rank of the correct candidate; pool_size if not found.

        An empty ranking raises ValueError.
        """
        if not ranked:
            raise ValueError(
                "empty ranked list — prediction should have been rejected "
                "as invalid (principle 4: no silent degradation)"
            )
        for k, item in enumerate(ranked, 1):
            if item == correct:
                return k
        return pool_size if pool_size is not None else len(ranked)

    def _reduce(self, ranks: List[int]) -> float:
        if not ranks:
            return 0.0
        if self.reduction == "median":
            return float(np.median(ranks))
        if self.reduction == "mean":
            return float(np.mean(ranks))
        return float(np.std(ranks))


    def compute(self,
                predictions: Any,
                ground_truths: Any,
                **kwargs) -> float:
        """Single-sample: predictions = ranked candidate list, gt = correct item."""
        return float(self._rank(predictions, ground_truths))

    def batch_compute(self,
                      predictions: List[Any],
                      ground_truths: List[Any],
                      **kwargs) -> float:
        """Batch: predictions = list of ranked lists, gts = correct items.

        subject_ids :  List[str]  — optional per-sample subject (for
                                    subject_agg=True, macro-average)
        """
        pool_size = kwargs.get("pool_size")
        ranks = [self._rank(p, g, pool_size=pool_size)
                 for p, g in zip(predictions, ground_truths)]
        subject_ids = kwargs.get("subject_ids")
        if self.subject_agg and subject_ids is not None:
            from collections import defaultdict
            groups = defaultdict(list)
            for r, sid in zip(ranks, subject_ids):
                groups[sid].append(r)
            if not groups:
                return 0.0
            return float(np.mean([self._reduce(v) for v in groups.values()]))
        return self._reduce(ranks)


    def reset(self):
        pass
