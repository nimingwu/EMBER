"""GLIM Orig. baseline: the GLIM framework with all domain prompts enabled.

Inference runs the shared GLIM pipeline over the ``glim_orig`` paths, which resolve a
checkpoint with ``use_null_prompt=False`` and zero prompt dropout.
"""
from __future__ import annotations

from pathlib import Path

from eeg2x.datasets import DatasetSpec
from eeg2x.frameworks.glim.pipeline import (
    resolve_paths as _resolve_text_paths,
    run_inference as _run_text,
)


def run_inference(dataset: DatasetSpec, *, device: str = "cuda:0",
                  noise: str = "none", noise_seed: int = 2000,
                  overwrite: bool = False) -> Path:
    paths = _resolve_text_paths(dataset, "glim_orig")
    return _run_text(paths, device=device, noise=noise,
                     noise_seed=noise_seed, overwrite=overwrite)


__all__ = ["run_inference"]
