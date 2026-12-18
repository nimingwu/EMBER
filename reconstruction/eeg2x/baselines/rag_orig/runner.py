"""RAG baseline: EEG encoding -> top-k retrieval library -> LLM fusion.

The EEG encoder outputs a sentence vector, the retrieval library returns k candidate
sentences, and an LLM fuses them into the final text. Inference loads
``artifacts/<dataset>/rag_orig/checkpoints/last.ckpt`` together with the ``index/``
in the same directory, and otherwise uses the checkpoint and index under the source
outputs directory. See ``train.py`` for the training and index-building entry point.
``--no-refine`` returns the top retrieved sentence directly.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader

from eeg2x import sources
from eeg2x.data import write_json
from eeg2x.datasets import DatasetSpec
from eeg2x.evaluation.api import evaluate_predictions
from eeg2x.paths import V2_TEXT_ROOT, V3_ROOT, require_v3_output
from eeg2x.protocol import SEED
from eeg2x.seeding import seed_everything, seed_worker

from .rag_text.dataset import RAGDataset
from .rag_text.module import RAGTextModule
from .rag_text.refine import LLMRefiner
from .rag_text.retrieval import RetrievalIndex, index_dir_of

log = logging.getLogger("eeg2x.baselines.rag_orig")

DEFAULT_LLM = "Qwen/Qwen2.5-7B-Instruct"

_HPARAM_KEYS = ("n_channels", "n_times", "out_dim", "width", "n_res_blocks",
                "dropout", "lr", "weight_decay", "max_epochs")


def run_inference(dataset: DatasetSpec, *, device: str = "cuda:0",
                  noise: str = "none", noise_seed: int = SEED,
                  overwrite: bool = False, batch_size: int = 24,
                  rag_k: int = 3, llm_batch_size: int = 8,
                  no_refine: bool = False,
                  limit: int | None = None) -> Path:
    track = sources.rag_run(dataset.name)
    source = V2_TEXT_ROOT / "outputs" / track.run
    h5_dir = V2_TEXT_ROOT / track.h5
    clean_root = require_v3_output(
        V3_ROOT / "artifacts" / dataset.name / "rag_orig")
    trained_checkpoint = clean_root / "checkpoints" / "last.ckpt"
    trained_index = clean_root / "index"
    if trained_checkpoint.is_file():
        if not trained_index.is_dir():
            raise FileNotFoundError(
                f"trained RAG checkpoint exists but index is missing: "
                f"{trained_index}; rerun `--stages train` or remove the checkpoint")
        checkpoint = trained_checkpoint
        index_dir = trained_index
        refinement_cache = clean_root / "refinement_cache.jsonl"
    else:
        checkpoint = source / "checkpoints" / "last.ckpt"
        index_dir = source
        refinement_cache = source / "refinement_cache.jsonl"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"missing RAG checkpoint {checkpoint}")

    output_root = clean_root
    if noise != "none":
        output_root = require_v3_output(clean_root / "noise_control")
    output_root.mkdir(parents=True, exist_ok=True)
    predictions_path = output_root / "predictions" / "preds_sentence_generation.json"
    if predictions_path.is_file() and not overwrite:
        log.info("reusing predictions: %s", predictions_path)
    else:
        seed_everything(SEED)
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        target = torch.device(device)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        hparams = state.get("hyper_parameters", {})
        model = RAGTextModule(**{k: hparams[k] for k in _HPARAM_KEYS
                                 if k in hparams})
        model.load_state_dict(state.get("state_dict", state), strict=False)
        model.to(target).eval()

        index = RetrievalIndex.load(index_dir)
        dataset_ = RAGDataset(str(h5_dir), "test", None)
        loader = DataLoader(dataset_, batch_size=batch_size, shuffle=False,
                            num_workers=2, worker_init_fn=seed_worker)
        generator = (torch.Generator(device=target).manual_seed(noise_seed)
                     if noise == "gaussian" else None)
        refiner = None
        if not no_refine:
            refiner = LLMRefiner(
                DEFAULT_LLM, cache_path=refinement_cache)
        predictions: Dict[str, Dict[str, str]] = {}
        pending: list = []
        n_fallback = 0

        def drain(force: bool = False) -> None:
            nonlocal pending, n_fallback
            if refiner is None:
                return
            while pending and (force or len(pending) >= llm_batch_size):
                chunk, pending = (pending[:llm_batch_size],
                                  pending[llm_batch_size:])
                texts = refiner.refine([c[1] for c in chunk],
                                       batch_size=llm_batch_size)
                for (sid, _), (text, fallback) in zip(chunk, texts):
                    predictions[sid] = {"generated_text": text}
                    n_fallback += int(fallback)

        with torch.no_grad():
            for batch in loader:
                eeg = batch["eeg"].to(target).float()
                if generator is not None:
                    eeg = torch.randn(eeg.shape, generator=generator,
                                      device=target, dtype=eeg.dtype)
                with torch.autocast(device_type=target.type, dtype=torch.bfloat16,
                                    enabled=target.type == "cuda"):
                    z = model.decode(eeg)
                hits = index.search(z.float().cpu(), rag_k)
                for sid, row_hits in zip((str(s) for s in batch["sample id"]), hits):
                    texts_hit = [hit.text for hit in row_hits]
                    if refiner is None:
                        predictions[sid] = {"generated_text":
                                            texts_hit[0] if texts_hit else ""}
                    else:
                        pending.append((sid, texts_hit))
                drain()
                if limit is not None and len(predictions) + len(pending) >= limit:
                    break
        drain(force=True)
        if pending:
            raise RuntimeError(f"{len(pending)} samples were not refined")
        write_json(predictions_path, predictions)
        write_json(predictions_path.with_name("predictions.meta.json"), {
            "variant": "rag", "dataset": dataset.name,
            "h5_dir": str(h5_dir), "checkpoint": str(checkpoint),
            "llm_id": DEFAULT_LLM, "rag_k": rag_k, "refined": refiner is not None,
            "n_fallback": n_fallback,
            "fallback_rate": (n_fallback / len(predictions)) if predictions else 0.0,
            "n_index_items": len(index), "noise": noise,
            "noise_seed": int(noise_seed), "n_predictions": len(predictions),
        })

    evaluation = evaluate_predictions(
        task="sentence_generation", h5_dir=h5_dir,
        predictions_path=predictions_path,
        output_path=output_root / "evaluation" / "report_semkey.json",
        metrics=None)
    write_json(output_root / "run_config.json", {
        "experiment_id": output_root.name,
        "dataset": dataset.name, "task": "sentence_generation",
        "model": "rag_orig", "pipeline": "EEG encoder -> retrieval top-k -> "
        f"{DEFAULT_LLM} fusion",
        "noise": noise, "noise_seed": int(noise_seed),
        "checkpoint": str(checkpoint), "seed": SEED,
        "derived_inputs_used": False,
    })
    return evaluation


__all__ = ["run_inference"]
