"""Path and weight bootstrap for the AVDE baseline.

AVDE is a two-stage autoregressive decoder: a LaBraM encoder fine-tuned with a
bidirectional contrastive objective (Stage 1) followed by a VAR "next-scale
prediction" transformer that turns the EEG embedding into multi-scale VQ-VAE
tokens (Stage 2).

The baseline modules use flat top-level imports (``import dist``, ``from models
import ...``, ``from utils import ...``, ``from eeg_data.dataset import ...``),
so this module puts the baseline package directory and the benchmark root on
``sys.path``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


from eeg2x import sources


AVDE_ROOT = Path(__file__).resolve().parent
BENCHMARK_ROOT = AVDE_ROOT.parents[2]



PRETRAINED_DIR = AVDE_ROOT / "pretrained"
LABRAM_CKPT = PRETRAINED_DIR / sources.avde_weight("labram")
VAE_CKPT = PRETRAINED_DIR / sources.avde_weight("vae")
VAR_CKPT = PRETRAINED_DIR / sources.avde_weight("var")


def install() -> Path:
    """Put the baseline package directory and the benchmark root on ``sys.path``."""
    for path in (str(AVDE_ROOT), str(BENCHMARK_ROOT)):
        if path not in sys.path:
            sys.path.insert(0, path)
    return AVDE_ROOT


def require_pretrained() -> Path:
    """Return the pretrained directory, raising if a frozen weight file is missing."""
    missing = [str(path) for path in (LABRAM_CKPT, VAE_CKPT, VAR_CKPT)
               if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"AVDE baseline is missing frozen weights: {missing}")
    return PRETRAINED_DIR


def torchrun_env(port: int) -> dict:
    """Environment for a single-process ``torchrun`` stage.

    Sets the process-group address and port, single-threaded BLAS, a fixed hash
    seed, and exports the benchmark root on ``PYTHONPATH``.
    """
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "2000"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["WANDB_MODE"] = "disabled"
    env["WANDB_DISABLED"] = "true"
    env["MASTER_ADDR"] = "127.0.0.1"
    env["MASTER_PORT"] = str(port)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(BENCHMARK_ROOT), env["PYTHONPATH"]] if env.get("PYTHONPATH")
        else [str(BENCHMARK_ROOT)])
    return env
