"""Noise control: run inference with each trial's EEG replaced by Gaussian noise.

Every trial's EEG is replaced by noise of the same shape while captions,
labels and prompts stay untouched, which shows how much of the output comes
from the language/visual prior.

Conventions enforced here:

1. A noise run writes to a separate path: :func:`variant_path` appends a
   ``_noise`` suffix while callers keep passing the clean path.
2. Condition metadata lives in a sidecar ``<stem>.meta.json``, because every
   top-level key of the predictions JSON is read as a sample id.
3. The seed is fixed, recorded and served by one generator, so the same batch
   size and data order reproduce the same noise.

The replacement is standard normal noise, matching the image and text noise
controls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


MODE_NONE = "none"

MODE_GAUSSIAN = "gaussian"
MODES = (MODE_NONE, MODE_GAUSSIAN)


SUFFIX = "_noise"

_mode: str = MODE_NONE
_seed: Optional[int] = None
_rng: Optional[np.random.Generator] = None


def configure(mode: str, seed: Optional[int] = None) -> None:
    """Arm or disarm the control before inference.

    ``seed`` defaults to the benchmark seed when omitted; it is recorded in the
    sidecar so a run can be reproduced.
    """

    global _mode, _seed, _rng
    if mode not in MODES:
        raise ValueError(f"unknown noise mode {mode!r}; expected one of {list(MODES)}")
    _mode = mode
    _seed = None if seed is None else int(seed)




    _rng = np.random.default_rng(_seed) if mode == MODE_GAUSSIAN else None


def add_cli_arguments(parser: Any) -> None:
    """Register the shared ``--noise`` / ``--noise-seed`` flags on a parser.

    One definition keeps every driver's control identical (same defaults, same
    suffix behaviour).
    """

    parser.add_argument(
        "--noise", choices=MODES, default=MODE_NONE,
        help="noise control: replace each trial's EEG with N(0, 1) and write "
             "the predictions and report under *_noise names, leaving the "
             "clean artefacts alone")
    parser.add_argument(
        "--noise-seed", type=int, default=None,
        help="seed for the noise draw (default: the benchmark SEED)")


def configure_from_args(args: Any, default_seed: int,
                        logger: Any = None) -> None:
    """Arm the control from parsed CLI flags and report the active mode."""

    configure(getattr(args, "noise", MODE_NONE),
              default_seed if getattr(args, "noise_seed", None) is None
              else args.noise_seed)
    if enabled():
        message = (
            "NOISE CONTROL ARMED -- every trial's EEG is replaced with "
            f"N(0, 1) (seed {_seed}). Predictions and report go to *_noise "
            "paths; the clean artefacts are untouched.")
        if logger is not None:
            logger.warning(message)
        else:
            print("WARNING: " + message, flush=True)


def mode() -> str:
    return _mode


def enabled() -> bool:
    return _mode != MODE_NONE


def seed() -> Optional[int]:
    return _seed


def maybe_noise(array: Any) -> Any:
    """The clean array, or an N(0, 1) replacement for it."""

    if not enabled() or array is None:
        return array

    x = np.asarray(array)
    if x.size == 0:
        return array

    drawn = _generator().standard_normal(x.shape).astype(np.float32)
    return drawn.astype(x.dtype, copy=False)


def _generator() -> np.random.Generator:
    global _rng
    if _rng is None:
        _rng = np.random.default_rng(_seed)
    return _rng


def variant_path(path: Any) -> Path:
    """``preds_video_generation.json`` -> ``..._noise.json`` when armed.

    Returns ``path`` untouched in the clean condition, so callers can pass the
    result straight to the evaluator.
    """

    p = Path(path)
    if not enabled():
        return p
    return p.with_name(f"{p.stem}{SUFFIX}{p.suffix}")


def describe() -> Dict[str, Any]:
    """The conditioning block written into every sidecar."""

    return {
        "noise": _mode,
        "noise_seed": _seed,
        "noise_scale": "N(0,1)" if enabled() else None,
        "reference": ("EEG2X-Benchmark-v2-GS/NOISE_EXPERIMENT.md; GLIM "
                      "eval_noise_input"),
    }


def write_meta(predictions_path: Any, **extra: Any) -> Path:
    """Write ``<stem>.meta.json`` beside a predictions file.

    ``extra`` carries run metadata known to the caller -- h5 directory,
    checkpoint, dataset, subject. Written only when the control is armed.
    """

    path = Path(predictions_path)
    if not enabled():
        return path
    meta = dict(describe())
    meta.update(extra)
    out = path.with_name(f"{path.stem}.meta.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return out
