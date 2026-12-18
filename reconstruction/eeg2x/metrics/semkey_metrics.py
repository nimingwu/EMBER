"""
SemKey metrics for sentence generation.

Scores generated sentences along four axes: BLEU under two reference
protocols (``mtv`` rewritten variants and ``standard`` raw reference), N-way
retrieval accuracy over SBERT embeddings, surface statistics (content-word
recall, Dist-N, head entropy), and embedding-space quality (Fréchet distance
and cosine similarity).

CJK text is tokenised character by character; non-CJK text uses NLTK word
tokenisation. N-way retrieval, Dist-N, head entropy and Fréchet distance are
corpus-level and are computed through ``batch_compute``.
"""

from __future__ import annotations

import logging
import os
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from .base import Metric
from .tokenization import contains_cjk, retokenize, tokenize
from eeg2x import roots

log = logging.getLogger(__name__)



_NLTK_CANDIDATES = (str(roots.nltk_data()),)





SEMKEY_SBERT_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"




_SBERT_CACHE: Dict[str, Any] = {}


def _ensure_nltk() -> None:


    from .tokenization import ensure_nltk
    ensure_nltk()


def _device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _sbert_cache_dir() -> str:
    """Directory of the shared HuggingFace cache for SBERT weights.

    Keeps the SBERT weights in the same cache the EEG encoders use.
    """
    return str(roots.hf_cache())


def _get_sbert(model_name: str, device: Optional[str] = None):
    from sentence_transformers import SentenceTransformer
    device = device or _device()
    key = f"{model_name}|{device}"
    if key not in _SBERT_CACHE:
        _SBERT_CACHE[key] = SentenceTransformer(
            model_name, device=device, cache_folder=_sbert_cache_dir())
    return _SBERT_CACHE[key]


def _as_str_list(values) -> List[str]:
    out = []
    for v in values:
        if v is None:
            out.append("")
        elif isinstance(v, float) and v != v:
            out.append("")
        else:
            out.append(str(v))
    return out


def _surface_tokens(text: str, *, lower_first: bool) -> List[str]:
    """Tokens for the surface metrics (Dist-N and head entropy).

    CJK text is split into characters. Non-CJK text goes through NLTK
    ``word_tokenize``, lower-casing first when ``lower_first`` is set.
    """
    if contains_cjk(text):
        return tokenize(text)
    from nltk.tokenize import word_tokenize
    return word_tokenize(text.lower() if lower_first else text)


def _chinese_stop_chars() -> set:
    """Single-character entries of NLTK's Chinese stopword list.

    The list holds words of varying length; the single characters apply to a
    character-level content-word filter.
    """
    from nltk.corpus import stopwords
    return {w for w in stopwords.words("chinese") if len(w) == 1}






class SemKeyBLEU(Metric):
    """BLEU-N averaged per sample, under one of the two reference protocols.

    Parameters
    ----------
    order : int
        n-gram order.
    protocol : {"mtv", "standard"}
        ``mtv`` scores against ``kwargs["mtv_references"]``, the rewritten
        variant list; ``standard`` scores against the single ground-truth
        ``sentence_text``.
    """

    def __init__(self, order: int = 1, protocol: str = "mtv"):
        if protocol not in ("mtv", "standard"):
            raise ValueError(f"unknown protocol {protocol!r}")
        self.order = int(order)
        self.protocol = protocol

    @property
    def name(self) -> str:
        return f"semkey_bleu{self.order}_{self.protocol}"

    @property
    def applicable(self) -> List[str]:
        return ["sentence_generation"]

    def compute(self, predictions: Any, ground_truths: Any, **kwargs) -> float:
        refs = kwargs.get("references")
        if self.protocol == "mtv":
            if not refs:
                raise ValueError(
                    "semkey MTV BLEU needs kwargs['references'] (the variant "
                    "list per sample); pass mtv_references from the HDF5 "
                    "target_texts_json field")
            return self._bleu(predictions, list(refs))
        return self._bleu(predictions, [ground_truths])

    def _bleu(self, pred: str, refs: List[str]) -> float:
        from torchmetrics.functional.text import bleu_score




        return float(bleu_score([retokenize(pred) or " "],
                                [[retokenize(r) for r in refs]],
                                n_gram=self.order).item())

    def batch_compute(self, predictions: List[Any], ground_truths: List[Any],
                      **kwargs) -> float:
        import numpy as np
        preds = _as_str_list(predictions)
        gts = _as_str_list(ground_truths)
        mtv = kwargs.get("mtv_references")
        if self.protocol == "mtv" and not mtv:
            raise ValueError(
                "semkey MTV BLEU requires the HDF5 'target_texts_json' field; "
                "this dataset does not provide it")
        scores = []
        for i, (p, g) in enumerate(zip(preds, gts)):
            refs: List[str] = list(mtv[i]) if self.protocol == "mtv" else [g]
            try:
                scores.append(self._bleu(p, refs))
            except Exception as exc:
                log.warning("semkey BLEU failed for sample %d: %s", i, exc)
        return float(np.mean(scores)) if scores else 0.0






class SemKeyNwayRetrieval(Metric):
    """N-way retrieval accuracy over SBERT embeddings."""

    def __init__(self, n_ways: int = 2, num_trials: int = 10000,
                 model_name: str = SEMKEY_SBERT_MODEL):
        self.n = int(n_ways)
        self.num_trials = int(num_trials)
        self.model_name = model_name

    @property
    def name(self) -> str:
        return f"semkey_nway_{self.n}"

    @property
    def applicable(self) -> List[str]:
        return ["sentence_generation"]

    def compute(self, predictions: Any, ground_truths: Any, **kwargs) -> float:
        raise NotImplementedError(
            "semkey N-way retrieval is a corpus-level metric; call batch_compute")

    def batch_compute(self, predictions: List[Any], ground_truths: List[Any],
                      **kwargs) -> float:
        import torch
        preds = _as_str_list(predictions)
        gts = _as_str_list(ground_truths)
        total = len(preds)
        if total < self.n:
            log.warning("not enough samples (%d) for %d-way retrieval", total, self.n)
            return 0.0
        model = _get_sbert(self.model_name, kwargs.get("device"))
        pred_emb = model.encode(preds, batch_size=64, convert_to_tensor=True,
                                show_progress_bar=False, normalize_embeddings=True)
        tgt_emb = model.encode(gts, batch_size=64, convert_to_tensor=True,
                               show_progress_bar=False, normalize_embeddings=True)
        torch.random.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        accs = []
        for _ in range(self.num_trials):
            idx = torch.randperm(total)[: self.n]
            sim = torch.mm(pred_emb[idx], tgt_emb[idx].transpose(0, 1))
            correct = (sim.argmax(dim=1) == torch.arange(self.n, device=sim.device)).sum().item()
            accs.append(correct / self.n)
        return float(sum(accs) / len(accs))






class SemKeyContentRecall(Metric):
    """Proportion of reference content words recovered by the prediction.

    Stopwords are excluded from the content tokens. For CJK references the
    comparison works at the character level, with characters minus the
    single-character entries of NLTK's Chinese stopword list.
    """

    @property
    def name(self) -> str:
        return "semkey_content_recall"

    @property
    def applicable(self) -> List[str]:
        return ["sentence_generation"]

    def compute(self, predictions: Any, ground_truths: Any, **kwargs) -> float:
        return self.batch_compute([predictions], [ground_truths], **kwargs)

    def batch_compute(self, predictions: List[Any], ground_truths: List[Any],
                      **kwargs) -> float:
        _ensure_nltk()
        from nltk.tokenize import word_tokenize
        from nltk.corpus import stopwords
        stop = set(stopwords.words("english"))
        zh_stop = None
        preds = _as_str_list(predictions)
        gts = _as_str_list(ground_truths)
        total, valid = 0.0, 0
        for pred, ref in zip(preds, gts):
            if contains_cjk(ref):
                if zh_stop is None:
                    zh_stop = _chinese_stop_chars()
                ref_c = [c for c in tokenize(ref)
                         if c.isalnum() and c not in zh_stop]
                pred_c = [c for c in tokenize(pred)
                          if c.isalnum() and c not in zh_stop]
            else:
                ref_c = [w.lower() for w in word_tokenize(ref)
                         if w.isalnum() and w.lower() not in stop]
                pred_c = [w.lower() for w in word_tokenize(pred)
                          if w.isalnum() and w.lower() not in stop]
            if not ref_c:
                continue
            total += sum((Counter(pred_c) & Counter(ref_c)).values()) / len(ref_c)
            valid += 1
        return float(total / valid) if valid else 0.0


class SemKeyDistN(Metric):
    """Dist-N: unique n-grams / total n-grams over the whole generated corpus.

    CJK text is tokenised character by character, so its n-grams are character
    n-grams; non-CJK text uses word tokenisation.
    """

    def __init__(self, n: int = 1):
        self.n = int(n)

    @property
    def name(self) -> str:
        return f"semkey_dist_{self.n}"

    @property
    def applicable(self) -> List[str]:
        return ["sentence_generation"]

    def compute(self, predictions: Any, ground_truths: Any, **kwargs) -> float:
        raise NotImplementedError(
            "semkey Dist-N is a corpus-level metric; call batch_compute")

    def batch_compute(self, predictions: List[Any], ground_truths: List[Any],
                      **kwargs) -> float:
        _ensure_nltk()
        grams: List[Tuple[str, ...]] = []
        for sent in _as_str_list(predictions):
            toks = _surface_tokens(sent, lower_first=True)
            if len(toks) < self.n:
                continue
            grams.extend(tuple(toks[i:i + self.n]) for i in range(len(toks) - self.n + 1))
        return float(len(set(grams)) / len(grams)) if grams else 0.0


class SemKeyHeadEntropy(Metric):
    """Shannon entropy (bits) of the first-two-token prefix distribution.

    CJK text is tokenised character by character, so the two-token prefix is
    the first two characters.
    """

    @property
    def name(self) -> str:
        return "semkey_head_entropy"

    @property
    def applicable(self) -> List[str]:
        return ["sentence_generation"]

    def compute(self, predictions: Any, ground_truths: Any, **kwargs) -> float:
        raise NotImplementedError(
            "semkey head entropy is a corpus-level metric; call batch_compute")

    def batch_compute(self, predictions: List[Any], ground_truths: List[Any],
                      **kwargs) -> float:
        import numpy as np
        _ensure_nltk()
        prefixes = []
        for s in _as_str_list(predictions):
            toks = _surface_tokens(s, lower_first=True)
            if len(toks) >= 2:
                prefixes.append(tuple(toks[:2]))
        if not prefixes:
            return 0.0
        counts = Counter(prefixes)
        total = sum(counts.values())
        return float(-sum((c / total) * np.log2(c / total) for c in counts.values()))






class SemKeyFrechetDistance(Metric):
    """Fréchet distance between prediction and reference SBERT embeddings.

    Lower is better.
    """

    def __init__(self, model_name: str = SEMKEY_SBERT_MODEL):
        self.model_name = model_name

    @property
    def name(self) -> str:
        return "semkey_frechet_distance"

    @property
    def applicable(self) -> List[str]:
        return ["sentence_generation"]

    def compute(self, predictions: Any, ground_truths: Any, **kwargs) -> float:
        raise NotImplementedError(
            "semkey Frechet distance is a corpus-level metric; call batch_compute")

    def batch_compute(self, predictions: List[Any], ground_truths: List[Any],
                      **kwargs) -> float:
        import numpy as np
        import scipy.linalg
        preds = _as_str_list(predictions)
        gts = _as_str_list(ground_truths)
        model = _get_sbert(self.model_name, kwargs.get("device"))
        a = np.asarray(model.encode(preds, batch_size=64, convert_to_tensor=False,
                                    show_progress_bar=False), dtype=np.float64)
        b = np.asarray(model.encode(gts, batch_size=64, convert_to_tensor=False,
                                    show_progress_bar=False), dtype=np.float64)
        return float(_frechet(a, b))


def _frechet(act1, act2) -> float:
    """Fréchet distance between two Gaussian moment estimates.

    Covariances are jittered for numerical stability.
    """
    import numpy as np
    import scipy.linalg
    mu1, sigma1 = np.mean(act1, axis=0), np.cov(act1, rowvar=False)
    mu2, sigma2 = np.mean(act2, axis=0), np.cov(act2, rowvar=False)
    ssdiff = float(np.sum((mu1 - mu2) ** 2.0))
    eps = 1e-6
    sigma1 = sigma1 + np.eye(sigma1.shape[0]) * eps
    sigma2 = sigma2 + np.eye(sigma2.shape[0]) * eps
    covmean = scipy.linalg.sqrtm(sigma1.dot(sigma2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = ssdiff + float(np.trace(sigma1 + sigma2 - 2.0 * covmean))
    return max(0.0, fid)






class SemKeySBERTCosine(Metric):
    """Mean cosine similarity between prediction and reference SBERT vectors."""

    def __init__(self, model_name: str = SEMKEY_SBERT_MODEL):
        self.model_name = model_name

    @property
    def name(self) -> str:
        return "semkey_sbert_cosine"

    @property
    def applicable(self) -> List[str]:
        return ["sentence_generation"]

    def compute(self, predictions: Any, ground_truths: Any, **kwargs) -> float:
        return self.batch_compute([predictions], [ground_truths], **kwargs)

    def batch_compute(self, predictions: List[Any], ground_truths: List[Any],
                      **kwargs) -> float:
        import torch
        import torch.nn.functional as F
        preds = _as_str_list(predictions)
        gts = _as_str_list(ground_truths)
        if not preds:
            return 0.0
        model = _get_sbert(self.model_name, kwargs.get("device"))
        pe = model.encode(preds, batch_size=64, convert_to_tensor=True,
                          show_progress_bar=False)
        te = model.encode(gts, batch_size=64, convert_to_tensor=True,
                          show_progress_bar=False)
        return float(F.cosine_similarity(pe, te, dim=1).mean().item())


class SemKeyLengthMAE(Metric):
    """Mean absolute error of sentence length in words."""

    @property
    def name(self) -> str:
        return "semkey_length_mae"

    @property
    def applicable(self) -> List[str]:
        return ["sentence_generation"]

    def compute(self, predictions: Any, ground_truths: Any, **kwargs) -> float:
        return self.batch_compute([predictions], [ground_truths], **kwargs)

    def batch_compute(self, predictions: List[Any], ground_truths: List[Any],
                      **kwargs) -> float:
        import numpy as np
        _ensure_nltk()
        from nltk.tokenize import word_tokenize
        diffs = []
        for p, g in zip(_as_str_list(predictions), _as_str_list(ground_truths)):
            diffs.append(abs(len(word_tokenize(p)) - len(word_tokenize(g))))
        return float(np.mean(diffs)) if diffs else 0.0






def default_metrics() -> Dict[str, Metric]:
    """Metric instances keyed by registry name."""
    out: Dict[str, Metric] = {}
    for order in (1, 2):
        for proto in ("mtv", "standard"):
            m = SemKeyBLEU(order=order, protocol=proto)
            out[m.name] = m
    for n in (2, 4, 10, 24):
        m = SemKeyNwayRetrieval(n_ways=n)
        out[m.name] = m
    for n in (1, 2):
        m = SemKeyDistN(n=n)
        out[m.name] = m
    for m in (SemKeyContentRecall(), SemKeyHeadEntropy(),
              SemKeyFrechetDistance(), SemKeySBERTCosine(), SemKeyLengthMAE()):
        out[m.name] = m
    return out
