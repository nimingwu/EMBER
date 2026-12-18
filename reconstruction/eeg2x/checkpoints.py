"""Checkpoint loading with allowed read roots.

Permitted read roots default to the output and artifact roots and can be overridden with
``EEG2X_CHECKPOINT_ROOTS`` (separated by ``os.pathsep``).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

import torch
from torch import nn

from .paths import V2_ROOT, V3_ROOT


def allowed_roots() -> tuple[Path, ...]:
    override = os.environ.get("EEG2X_CHECKPOINT_ROOTS")
    if override:
        return tuple(Path(p).expanduser().resolve()
                     for p in override.split(os.pathsep) if p)
    return (V3_ROOT, V2_ROOT)


def _require_readable(path: str | Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not any(resolved == root or root in resolved.parents
               for root in allowed_roots()):
        raise ValueError(
            f"checkpoint {resolved} is outside the allowed roots "
            f"{[str(r) for r in allowed_roots()]}; set EEG2X_CHECKPOINT_ROOTS to "
            "extend this")
    if not resolved.is_file():
        raise FileNotFoundError(f"checkpoint not found: {resolved}")
    return resolved


def load_state_checkpoint(model: nn.Module, checkpoint_path: str | Path, *,
                          expected_type: str | None = None) -> Dict[str, object]:
    """Load a state dict into ``model`` and validate its artifact metadata.

    Raises ``ValueError`` when the path lies outside :func:`allowed_roots`, when
    ``artifact_type`` mismatches ``expected_type``, when ``model_state`` is missing, or
    when the checkpoint records derived external inputs.
    """
    checkpoint = _require_readable(checkpoint_path)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_state" not in payload:
        raise ValueError(f"Invalid ATM checkpoint: {checkpoint}")
    if expected_type is not None and payload.get("artifact_type") != expected_type:
        raise ValueError(
            f"Checkpoint {checkpoint} is {payload.get('artifact_type')!r}, "
            f"expected {expected_type!r}")
    if bool(payload.get("derived_inputs_used", True)):
        raise ValueError(
            f"Checkpoint used forbidden external derived inputs: {checkpoint}")
    model.load_state_dict(payload["model_state"])
    return payload


__all__ = ["allowed_roots", "load_state_checkpoint"]
