"""
Speech retrieval metrics at two granularities.

Instance level: the candidate pool contains duplicate word texts, so the
ground truth is a word instance id and a hit is that instance appearing at a
top-k or rank position.

Word-type level: instance-level predictions and candidate-pool entries are
aggregated per word text before ranking, and the ground truth is the word
text. ``subject-agg`` aggregates within each subject and macro-averages
across subjects; ``size_250`` restricts evaluation to the most frequent word
types.
"""

from __future__ import annotations

import numpy as np
from typing import Any, List, Optional
from collections import defaultdict

from .base import Metric






def _group_by_subject(predictions, ground_truths, subject_ids):
    """Group by subject_ids; returns {subject: (preds, gts)}."""
    groups = defaultdict(lambda: ([], []))
    for p, g, s in zip(predictions, ground_truths, subject_ids):
        groups[s][0].append(p)
        groups[s][1].append(g)
    return groups


def _group_by_subject_list(items, subject_ids):
    """Group any list by subject_ids; returns {subject: [items]}."""
    groups = defaultdict(list)
    for item, s in zip(items, subject_ids):
        groups[s].append(item)
    return groups


def _top_frequent_word_types(word_texts, k=250):
    """Return the k most frequent word types among ``word_texts``.

    Returns
    -------
    set of str  the high-frequency word types to keep
    """
    from collections import Counter
    freq = Counter(word_texts)
    return {w for w, _ in freq.most_common(k)}


def _instance_aggregate(predictions, ground_truths, word_texts,
                        candidate_pool_word_texts):
    """Aggregate instance-level predictions into word-type-level rankings.

    For each query word type, average the embeddings of its multiple EEG
    predictions; also average the embeddings of multiple occurrences of the
    same word type in the candidate pool; then rank by word-type text.

    Parameters
    ----------
    predictions : list[list]  per sample, the ranked list of candidate instance ids
                              (word_order strings)
    ground_truths : list[str]  per sample, the correct instance id (word_order string)
    word_texts : list[str]     the word text for each sample
    candidate_pool_word_texts : list[str]  mapping from candidate-pool id to word text

    Returns
    -------
    preds_agg : list[list[str]]   deduplicated word-type ranking (list of word texts)
    gts_agg : list[str]           ground truth for the deduplicated word types (word text)
    """











    unique_word_types = sorted(set(word_texts))

    n_cand = len(candidate_pool_word_texts)

    agg_preds = []
    agg_gts = []

    for qtype in unique_word_types:

        idxs = [i for i, wt in enumerate(word_texts) if wt == qtype]
        if not idxs:
            continue


        cand_scores = np.zeros(n_cand)
        for i in idxs:
            ranked = predictions[i]
            for rank_pos, inst_id in enumerate(ranked):
                cand_idx = int(inst_id)
                if 0 <= cand_idx < n_cand:

                    cand_scores[cand_idx] += 1.0 / (rank_pos + 1)


        sorted_cand_indices = np.argsort(-cand_scores)
        agg_pred = [candidate_pool_word_texts[idx] for idx in sorted_cand_indices]
        agg_preds.append(agg_pred)
        agg_gts.append(qtype)

    return agg_preds, agg_gts


def _filter_size_250(predictions, ground_truths, word_texts,
                     candidate_pool_word_texts, top_250_set):
    """Keep only the queries and candidates whose word is in the frequent-word-type
    set.

    candidate_pool is trimmed to the subset containing only frequent word types; the
    ranked_indices in predictions are remapped onto the trimmed pool.

    Returns (preds_filtered, gts_filtered, cand_pool_filtered), or None if the
    ground_truth is outside the frequent-word-type set.
    """

    keep_cand_mask = [w in top_250_set for w in candidate_pool_word_texts]
    old_to_new = {}
    new_cand_pool = []
    for i, (keep, w) in enumerate(zip(keep_cand_mask, candidate_pool_word_texts)):
        if keep:
            old_to_new[i] = len(new_cand_pool)
            new_cand_pool.append(w)

    new_preds = []
    new_gts = []
    for pred_ranked, gt, wt in zip(predictions, ground_truths, word_texts):
        if wt not in top_250_set:
            continue

        new_ranked = []
        for inst_id in pred_ranked:
            old_idx = int(inst_id)
            if old_idx in old_to_new:
                new_ranked.append(old_to_new[old_idx])
        if not new_ranked:
            continue
        new_preds.append(new_ranked)
        new_gts.append(wt)

    return new_preds, new_gts, new_cand_pool






def _instance_aggregate_emb(query_embs, query_word_texts,
                            cand_embs, cand_word_texts):
    """Embedding-level word-type aggregation.

    Steps:
      1. query side: per-dimension mean of EEG embeddings for the same word
         text
      2. candidate side: per-dimension mean of candidate embeddings for the
         same word text
      3. rank the aggregated queries/candidates by cosine similarity
    Candidate vectors and query vectors enter the ranking with their own norms.

    query_embs  : np.ndarray (N, D)   EEG embeddings
    cand_embs   : np.ndarray (M, D)   candidate embeddings
    query_word_texts : list[str]
    cand_word_texts  : list[str]

    Returns (agg_preds, agg_gts), both list[str] (word texts)
    """
    import pandas as pd
    from collections import defaultdict


    groups_q = defaultdict(list)
    for i, wt in enumerate(query_word_texts):
        groups_q[wt].append(i)
    unique_q = sorted(groups_q.keys())
    agg_q = np.zeros((len(unique_q), query_embs.shape[1]), dtype=np.float32)
    for j, wt in enumerate(unique_q):
        idxs = groups_q[wt]
        agg_q[j] = query_embs[idxs].mean(axis=0)


    groups_c = defaultdict(list)
    for i, wt in enumerate(cand_word_texts):
        groups_c[wt].append(i)

    seen_c = {}
    agg_c_list = []
    agg_c_texts = []
    for wt in cand_word_texts:
        if wt in seen_c:
            continue
        idxs = groups_c[wt]
        agg_c_list.append(cand_embs[idxs].mean(axis=0))
        agg_c_texts.append(wt)
        seen_c[wt] = True
    agg_c = np.stack(agg_c_list, axis=0)




    norms_c = np.linalg.norm(agg_c, axis=1, keepdims=True)
    norms_c = np.where(norms_c < 1e-8, 1e-8, norms_c)
    agg_c_norm = agg_c / norms_c
    sim = agg_q @ agg_c_norm.T


    agg_preds = []
    for j in range(len(unique_q)):
        order = np.argsort(-sim[j])
        agg_preds.append([agg_c_texts[k] for k in order])

    return agg_preds, unique_q






class SpeechTopKAccuracy(Metric):
    """Speech retrieval Top-K accuracy (instance-level).

    predictions : list[list]  each row is a ranked list of candidate instance ids
                              (word_order strings)
    ground_truths : list[str]  the correct instance id (word_order string)
    """

    def __init__(self, k: int = 1, subject_agg: bool = False):
        self.k = k
        self.subject_agg = subject_agg
        self._name = f"speech_top{k}_accuracy"

    @property
    def name(self) -> str:
        return self._name

    @property
    def applicable(self) -> List[str]:
        return ["speech_retrieval"]

    def _batch_score(self, predictions, ground_truths) -> float:
        correct = sum(1 for p, g in zip(predictions, ground_truths)
                      if g in p[:self.k])
        return correct / max(len(ground_truths), 1)

    def compute(self, predictions: Any, ground_truths: Any, **kwargs) -> float:
        return 1.0 if ground_truths in predictions[:self.k] else 0.0

    def batch_compute(self, predictions, ground_truths, **kwargs) -> float:
        subject_ids = kwargs.get("subject_ids")
        if self.subject_agg and subject_ids is not None:
            groups = _group_by_subject(predictions, ground_truths, subject_ids)
            if not groups:
                return 0.0
            scores = [self._batch_score(ps, gs) for ps, gs in groups.values()]
            return float(np.mean(scores))
        return self._batch_score(predictions, ground_truths)

    def reset(self):
        pass


class SpeechRetrievalRank(Metric):
    """Speech retrieval rank (instance-level): median / mean / std of the 1-based rank
    of the correct instance.

    On a miss, rank = pool_size (passed via kwargs; len(ranked) if not provided).
    """

    _REDUCTIONS = ("median", "mean", "std")

    def __init__(self, reduction: str = "median", subject_agg: bool = False):
        if reduction not in self._REDUCTIONS:
            raise ValueError(f"reduction must be one of {self._REDUCTIONS}")
        self.reduction = reduction
        self.subject_agg = subject_agg
        self._name = f"speech_{reduction}_retrieval_rank"

    @property
    def name(self) -> str:
        return self._name

    @property
    def applicable(self) -> List[str]:
        return ["speech_retrieval"]

    def _rank(self, ranked: List[Any], correct: Any,
              pool_size: Optional[int] = None) -> int:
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

    def compute(self, predictions: Any, ground_truths: Any, **kwargs) -> float:
        return float(self._rank(predictions, ground_truths,
                                pool_size=kwargs.get("pool_size")))

    def batch_compute(self, predictions, ground_truths, **kwargs) -> float:
        pool_size = kwargs.get("pool_size")
        ranks = [self._rank(p, g, pool_size=pool_size)
                 for p, g in zip(predictions, ground_truths)]
        subject_ids = kwargs.get("subject_ids")
        if self.subject_agg and subject_ids is not None:
            from collections import defaultdict
            groups = defaultdict(list)
            for r, s in zip(ranks, subject_ids):
                groups[s].append(r)
            if not groups:
                return 0.0
            return float(np.mean([self._reduce(v) for v in groups.values()]))
        return self._reduce(ranks)

    def reset(self):
        pass


class SpeechMeanAveragePrecision(Metric):
    """Speech retrieval mAP (instance-level): mean reciprocal rank of the correct
    instance."""

    @property
    def name(self) -> str:
        return "speech_map"

    @property
    def applicable(self) -> List[str]:
        return ["speech_retrieval"]

    def _ap(self, ranked: List[Any], correct: Any) -> float:
        for k, item in enumerate(ranked, 1):
            if item == correct:
                return 1.0 / k
        return 0.0

    def compute(self, predictions: Any, ground_truths: Any, **kwargs) -> float:
        return self._ap(predictions, ground_truths)

    def batch_compute(self, predictions, ground_truths, **kwargs) -> float:
        aps = [self._ap(p, g)
               for p, g in zip(predictions, ground_truths)]
        subject_ids = kwargs.get("subject_ids")
        if subject_ids is not None:
            groups = _group_by_subject(predictions, ground_truths, subject_ids)
            if not groups:
                return 0.0
            per_subj = [float(np.mean([self._ap(p, g) for p, g in zip(ps, gs)]))
                        for ps, gs in groups.values()]
            return float(np.mean(per_subj))
        return float(np.mean(aps)) if aps else 0.0

    def reset(self):
        pass






class _WordTypeTopKAccuracy(Metric):
    """Word-type aggregated Top-K accuracy.

    Multiple EEG predictions of the same word text are aggregated first, and the same
    word text in the candidate pool is also aggregated before ranking. GT = the
    word-text string.
    """

    def __init__(self, k: int = 1, size_250: bool = False):
        self.k = k
        self.size_250 = size_250
        suffix = "_size250" if size_250 else ""
        self._name = f"speech_top{k}_accuracy_instance-agg{suffix}"

    @property
    def name(self) -> str:
        return self._name

    @property
    def applicable(self) -> List[str]:
        return ["speech_retrieval"]

    def compute(self, predictions: Any, ground_truths: Any, **kwargs) -> float:
        return 1.0 if ground_truths in predictions[:self.k] else 0.0

    def batch_compute(self, predictions, ground_truths, **kwargs) -> float:
        word_texts = kwargs.get("word_texts")
        candidate_pool_word_texts = kwargs.get("candidate_pool_word_texts")


        query_embs = kwargs.get("query_embeddings")
        cand_embs = kwargs.get("candidate_embeddings")
        if query_embs is not None and cand_embs is not None and \
           word_texts is not None and candidate_pool_word_texts is not None:
            query = np.asarray(query_embs, dtype=np.float32)
            cand = np.asarray(cand_embs, dtype=np.float32)
            if self.size_250:
                top_set = _top_frequent_word_types(word_texts, k=250)
                mask_q = np.array([w in top_set for w in word_texts])
                mask_c = np.array([w in top_set for w in candidate_pool_word_texts])
                query = query[mask_q]
                cand = cand[mask_c]
                wts_q = [w for w, m in zip(word_texts, mask_q) if m]
                wts_c = [w for w, m in zip(candidate_pool_word_texts, mask_c) if m]
                if len(wts_q) == 0 or len(wts_c) == 0:
                    return 0.0
                agg_preds, agg_gts = _instance_aggregate_emb(
                    query, wts_q, cand, wts_c)
            else:
                agg_preds, agg_gts = _instance_aggregate_emb(
                    query, word_texts, cand, candidate_pool_word_texts)
        else:

            if not word_texts or not candidate_pool_word_texts:
                return 0.0
            if self.size_250:
                top_set = _top_frequent_word_types(word_texts, k=250)
                result = _filter_size_250(predictions, ground_truths, word_texts,
                                         candidate_pool_word_texts, top_set)
                if result is None:
                    return 0.0
                preds_f, gts_f, cand_pool_f = result
                if len(gts_f) == 0:
                    return 0.0
                agg_preds, agg_gts = _instance_aggregate(
                    preds_f, gts_f, gts_f, cand_pool_f)
            else:
                agg_preds, agg_gts = _instance_aggregate(
                    predictions, ground_truths, word_texts,
                    candidate_pool_word_texts)

        if not agg_gts:
            return 0.0
        correct = sum(1 for p, g in zip(agg_preds, agg_gts)
                    if g in p[:self.k])
        return correct / max(len(agg_gts), 1)

    def reset(self):
        pass


class _WordTypeRetrievalRank(Metric):
    """Word-type aggregated retrieval rank.

    median / mean / std of the 1-based rank of the correct word type.
    """

    _REDUCTIONS = ("median", "mean", "std")

    def __init__(self, reduction: str = "median", size_250: bool = False):
        if reduction not in self._REDUCTIONS:
            raise ValueError(f"reduction must be one of {self._REDUCTIONS}")
        self.reduction = reduction
        self.size_250 = size_250
        suffix = "_size250" if size_250 else ""
        self._name = f"speech_{reduction}_retrieval_rank_instance-agg{suffix}"

    @property
    def name(self) -> str:
        return self._name

    @property
    def applicable(self) -> List[str]:
        return ["speech_retrieval"]

    def compute(self, predictions: Any, ground_truths: Any, **kwargs) -> float:
        for k, item in enumerate(predictions, 1):
            if item == ground_truths:
                return float(k)
        return float(len(predictions))

    def batch_compute(self, predictions, ground_truths, **kwargs) -> float:
        word_texts = kwargs.get("word_texts")
        candidate_pool_word_texts = kwargs.get("candidate_pool_word_texts")

        query_embs = kwargs.get("query_embeddings")
        cand_embs = kwargs.get("candidate_embeddings")
        if query_embs is not None and cand_embs is not None and \
           word_texts is not None and candidate_pool_word_texts is not None:
            query = np.asarray(query_embs, dtype=np.float32)
            cand = np.asarray(cand_embs, dtype=np.float32)
            if self.size_250:
                top_set = _top_frequent_word_types(word_texts, k=250)
                mask_q = np.array([w in top_set for w in word_texts])
                mask_c = np.array([w in top_set for w in candidate_pool_word_texts])
                query = query[mask_q]
                cand = cand[mask_c]
                wts_q = [w for w, m in zip(word_texts, mask_q) if m]
                wts_c = [w for w, m in zip(candidate_pool_word_texts, mask_c) if m]
                if len(wts_q) == 0 or len(wts_c) == 0:
                    return 0.0
                agg_preds, agg_gts = _instance_aggregate_emb(
                    query, wts_q, cand, wts_c)
                pool_len = len(wts_c)
            else:
                agg_preds, agg_gts = _instance_aggregate_emb(
                    query, word_texts, cand, candidate_pool_word_texts)
                pool_len = len(candidate_pool_word_texts)
        else:
            if not word_texts or not candidate_pool_word_texts:
                return 0.0
            if self.size_250:
                top_set = _top_frequent_word_types(word_texts, k=250)
                result = _filter_size_250(predictions, ground_truths, word_texts,
                                         candidate_pool_word_texts, top_set)
                if result is None:
                    return 0.0
                preds_f, gts_f, cand_pool_f = result
                if len(gts_f) == 0:
                    return 0.0
                agg_preds, agg_gts = _instance_aggregate(
                    preds_f, gts_f, gts_f, cand_pool_f)
                pool_len = len(cand_pool_f)
            else:
                agg_preds, agg_gts = _instance_aggregate(
                    predictions, ground_truths, word_texts,
                    candidate_pool_word_texts)
                pool_len = len(candidate_pool_word_texts)

        ranks = []
        for p, g in zip(agg_preds, agg_gts):
            try:
                r = p.index(g) + 1
            except ValueError:
                r = pool_len
            ranks.append(r)

        if not ranks:
            return 0.0
        if self.reduction == "median":
            return float(np.median(ranks))
        if self.reduction == "mean":
            return float(np.mean(ranks))
        return float(np.std(ranks))

    def reset(self):
        pass


class _WordTypeSubjectAggTopKAccuracy(Metric):
    """Word-type subject-agg Top-K accuracy.

    Do instance-agg within each subject first, then macro-average across subjects.
    """

    def __init__(self, k: int = 1, size_250: bool = False):
        self.k = k
        self.size_250 = size_250
        suffix = "_size250" if size_250 else ""
        self._name = f"speech_top{k}_accuracy_subject-agg{suffix}"

    @property
    def name(self) -> str:
        return self._name

    @property
    def applicable(self) -> List[str]:
        return ["speech_retrieval"]

    def compute(self, predictions: Any, ground_truths: Any, **kwargs) -> float:
        return 1.0 if ground_truths in predictions[:self.k] else 0.0

    def batch_compute(self, predictions, ground_truths, **kwargs) -> float:
        word_texts = kwargs.get("word_texts")
        subject_ids = kwargs.get("subject_ids")
        candidate_pool_word_texts = kwargs.get("candidate_pool_word_texts")
        query_embs = kwargs.get("query_embeddings")
        cand_embs = kwargs.get("candidate_embeddings")
        use_emb = query_embs is not None and cand_embs is not None

        if not word_texts or not subject_ids or not candidate_pool_word_texts:
            return 0.0


        _query = np.asarray(query_embs, dtype=np.float32) if use_emb else None
        _cand = np.asarray(cand_embs, dtype=np.float32) if use_emb else None


        if use_emb:
            groups = defaultdict(list)
            for i, (wt, s) in enumerate(zip(word_texts, subject_ids)):
                groups[s].append(i)
        else:
            groups_raw = _group_by_subject_list(
                list(zip(predictions, ground_truths, word_texts)), subject_ids)
            groups = {s: list(range(len(items))) for s, items in groups_raw.items()}

        per_subj_scores = []
        for subj in sorted(set(subject_ids)):
            idxs = groups.get(subj, [])
            if not idxs:
                continue

            if use_emb:
                q = _query[idxs]
                wts = [word_texts[i] for i in idxs]
                if self.size_250:
                    top_set = _top_frequent_word_types(wts, k=250)
                    mask_q = np.array([w in top_set for w in wts])
                    mask_c = np.array([w in top_set for w in candidate_pool_word_texts])
                    if mask_q.sum() == 0 or mask_c.sum() == 0:
                        continue
                    agg_preds, agg_gts = _instance_aggregate_emb(
                        q[mask_q], [w for w, m in zip(wts, mask_q) if m],
                        _cand[mask_c],
                        [w for w, m in zip(candidate_pool_word_texts, mask_c) if m])
                else:
                    agg_preds, agg_gts = _instance_aggregate_emb(
                        q, wts, _cand, candidate_pool_word_texts)
            else:
                items = groups_raw[subj]
                preds = [it[0] for it in items]
                gts = [it[1] for it in items]
                wts = [it[2] for it in items]
                if self.size_250:
                    top_set = _top_frequent_word_types(wts, k=250)
                    result = _filter_size_250(preds, gts, wts,
                                             candidate_pool_word_texts, top_set)
                    if result is None:
                        continue
                    preds_f, gts_f, cand_pool_f = result
                    if len(gts_f) == 0:
                        continue
                    agg_preds, agg_gts = _instance_aggregate(
                        preds_f, gts_f, gts_f, cand_pool_f)
                else:
                    agg_preds, agg_gts = _instance_aggregate(
                        preds, gts, wts, candidate_pool_word_texts)

            if not agg_gts:
                continue
            correct = sum(1 for p, g in zip(agg_preds, agg_gts)
                        if g in p[:self.k])
            per_subj_scores.append(correct / max(len(agg_gts), 1))

        if not per_subj_scores:
            return 0.0
        return float(np.mean(per_subj_scores))

    def reset(self):
        pass


class _WordTypeSubjectAggRetrievalRank(Metric):
    """Word-type subject-agg retrieval rank.

    Do instance-agg rank computation within each subject first, then macro-average
    across subjects.
    """

    _REDUCTIONS = ("median", "mean", "std")

    def __init__(self, reduction: str = "median", size_250: bool = False):
        if reduction not in self._REDUCTIONS:
            raise ValueError(f"reduction must be one of {self._REDUCTIONS}")
        self.reduction = reduction
        self.size_250 = size_250
        suffix = "_size250" if size_250 else ""
        self._name = f"speech_{reduction}_retrieval_rank_subject-agg{suffix}"

    @property
    def name(self) -> str:
        return self._name

    @property
    def applicable(self) -> List[str]:
        return ["speech_retrieval"]

    def compute(self, predictions: Any, ground_truths: Any, **kwargs) -> float:
        for k, item in enumerate(predictions, 1):
            if item == ground_truths:
                return float(k)
        return float(len(predictions))

    def batch_compute(self, predictions, ground_truths, **kwargs) -> float:
        word_texts = kwargs.get("word_texts")
        subject_ids = kwargs.get("subject_ids")
        candidate_pool_word_texts = kwargs.get("candidate_pool_word_texts")
        query_embs = kwargs.get("query_embeddings")
        cand_embs = kwargs.get("candidate_embeddings")
        use_emb = query_embs is not None and cand_embs is not None

        if not word_texts or not subject_ids or not candidate_pool_word_texts:
            return 0.0

        _query = np.asarray(query_embs, dtype=np.float32) if use_emb else None
        _cand = np.asarray(cand_embs, dtype=np.float32) if use_emb else None

        def _reduce(ranks):
            if not ranks:
                return 0.0
            if self.reduction == "median":
                return float(np.median(ranks))
            if self.reduction == "mean":
                return float(np.mean(ranks))
            return float(np.std(ranks))

        if use_emb:
            groups = defaultdict(list)
            for i, (wt, s) in enumerate(zip(word_texts, subject_ids)):
                groups[s].append(i)
        else:
            groups_raw = _group_by_subject_list(
                list(zip(predictions, ground_truths, word_texts)), subject_ids)

        per_subj_reduced = []
        for subj in sorted(set(subject_ids)):
            if use_emb:
                idxs = groups.get(subj, [])
                if not idxs:
                    continue
                q = _query[idxs]
                wts = [word_texts[i] for i in idxs]
                if self.size_250:
                    top_set = _top_frequent_word_types(wts, k=250)
                    mask_q = np.array([w in top_set for w in wts])
                    mask_c = np.array([w in top_set for w in candidate_pool_word_texts])
                    if mask_q.sum() == 0 or mask_c.sum() == 0:
                        continue
                    agg_preds, agg_gts = _instance_aggregate_emb(
                        q[mask_q], [w for w, m in zip(wts, mask_q) if m],
                        _cand[mask_c],
                        [w for w, m in zip(candidate_pool_word_texts, mask_c) if m])
                    pool_len = mask_c.sum()
                else:
                    agg_preds, agg_gts = _instance_aggregate_emb(
                        q, wts, _cand, candidate_pool_word_texts)
                    pool_len = len(candidate_pool_word_texts)
            else:
                items = groups_raw.get(subj, [])
                if not items:
                    continue
                preds = [it[0] for it in items]
                gts = [it[1] for it in items]
                wts = [it[2] for it in items]
                if self.size_250:
                    top_set = _top_frequent_word_types(wts, k=250)
                    result = _filter_size_250(preds, gts, wts,
                                             candidate_pool_word_texts, top_set)
                    if result is None:
                        continue
                    preds_f, gts_f, cand_pool_f = result
                    if len(gts_f) == 0:
                        continue
                    agg_preds, agg_gts = _instance_aggregate(
                        preds_f, gts_f, gts_f, cand_pool_f)
                    pool_len = len(cand_pool_f)
                else:
                    agg_preds, agg_gts = _instance_aggregate(
                        preds, gts, wts, candidate_pool_word_texts)
                    pool_len = len(candidate_pool_word_texts)

            ranks = []
            for p, g in zip(agg_preds, agg_gts):
                try:
                    ranks.append(p.index(g) + 1)
                except ValueError:
                    ranks.append(pool_len)
            if ranks:
                per_subj_reduced.append(_reduce(ranks))

        if not per_subj_reduced:
            return 0.0
        return float(np.mean(per_subj_reduced))

    def reset(self):
        pass
