"""Full-set retrieval using NeuralBench's own aggregation and ranking metrics."""

from __future__ import annotations

import torch


def full_retrieval(predictions: torch.Tensor, targets: torch.Tensor, rows: list[dict]) -> dict:
    from neuralbench.callbacks import TestFullRetrievalMetrics
    from neuraltrain.metrics.metrics import Rank, TopkAcc

    if len(rows) != len(predictions) or targets.shape != predictions.shape:
        raise ValueError("Predictions, targets and sample identities must align")
    if not torch.isfinite(predictions).all() or not torch.isfinite(targets).all():
        raise ValueError("Nonfinite retrieval representations")
    metrics = {f"test/full_retrieval/top{k}_acc_subject-agg": TopkAcc(topk=k) for k in (1, 5, 10)}
    metrics["test/full_retrieval/median_rank_subject-agg"] = Rank(reduction="median")
    result = TestFullRetrievalMetrics._get_test_full_metrics(
        y_pred=predictions.cpu(),
        y_true=targets.cpu(),
        groups_pred=[row["target_id"] for row in rows],
        subjects_pred=[row["subject"] for row in rows],
        metrics=metrics,
        step_name="test",
        retrieval_set_size=None,
    )
    out = {key: float(value) for key, value in result.items()}
    out["n_candidates"] = len({row["target_id"] for row in rows})
    out["n_subject_target_queries"] = len({(r["subject"], r["target_id"]) for r in rows})
    return out
