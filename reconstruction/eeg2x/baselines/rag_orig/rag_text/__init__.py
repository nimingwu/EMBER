"""RAG-based EEG-to-Text: retrieval plus LLM fusion over EEG sentence embeddings.

The EEG encoder maps a sentence's EEG into the sentence-embedding space of
``all-mpnet-base-v2`` (cosine alignment). At inference, top-k cosine retrieval runs
over the sentence-embedding library of the training set, and an LLM fuses the k
retrieved sentences into the final output. Consequently:

* this package produces sentence embeddings, and an external LLM performs the wording
  from the retrieved sentences;
* the training target is a sentence embedding (``targets.py``);
* the retrieval library holds training-set rows, the leakage boundary.

Entry points: ``run_rag_text.py`` (training and index building),
``generate_sentence_predictions.py --variant rag`` (retrieval, fusion, prediction).
"""
from .dataset import RAGDataModule, RAGDataset
from .encoder import EEGChannelNetEncoder
from .module import RAGText, RAGTextModule
from .refine import LLMRefiner, build_prompt, parse_output
from .retrieval import RetrievalIndex
from .targets import SBERT_MODEL, build_targets

__all__ = [
    "RAGText", "RAGTextModule", "EEGChannelNetEncoder",
    "RAGDataset", "RAGDataModule",
    "RetrievalIndex", "LLMRefiner", "build_prompt", "parse_output",
    "build_targets", "SBERT_MODEL",
]
