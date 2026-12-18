"""
Base metric protocol shared by all evaluation metrics.

A metric subclass declares a name, the tasks it applies to, and a compute
routine, so the runner can call every metric through one interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class Metric(ABC):
    """Abstract metric with a uniform call signature.

    Subclasses define:
      - name         → short string key, e.g. "clip_similarity"
      - applicable   → which tasks this metric is relevant for
      - compute      → the metric computation
      - reset        → clear accumulated state (for batched / streaming eval)
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short unique key for the metric."""

    @property
    @abstractmethod
    def applicable(self) -> List[str]:
        """List of task types this metric applies to.
        e.g. ['image_retrieval', 'image_generation', 'concept_classification']
        """

    @abstractmethod
    def compute(self,
                predictions: Any,
                ground_truths: Any,
                **kwargs) -> float:
        """Compute the metric given predictions and ground truths.

        Parameters
        ----------
        predictions : model output (type varies by task).
            - retrieval:    list of ranked indices / candidate ids
            - generation:   list of generated image paths or tensors
            - classification: list of (predicted_class, class_probs) tuples
        ground_truths : ground-truth labels (type varies by task).
        **kwargs : optional extra context (e.g. candidate_pool, image_root).

        Returns
        -------
        score : float
        """

    @abstractmethod
    def batch_compute(self,
                      predictions: List[Any],
                      ground_truths: List[Any],
                      **kwargs) -> float:
        """Compute the metric over a batch of samples at once.

        Override where batch processing helps, e.g. encoding a stack of
        images in one forward pass.
        """

    def reset(self):
        """Clear accumulated state in stateful metrics."""
        pass

    def __repr__(self) -> str:
        return f"Metric({self.name})"
