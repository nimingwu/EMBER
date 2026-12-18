"""Load a checkpoint for the simplified Only-CLIP model.

The first-stage head is a single Linear layer; checkpoints that store
``ATMProjector`` keys are rejected, and ``subject_wise_linear.*`` entries are
the only ignored keys.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import torch

from eeg2x import encoders as encoder_registry
from eeg2x.checkpoints import load_state_checkpoint

from .model import OnlyClipModel


_IGNORED_PREFIXES = ("subject_wise_linear.",)


def _migrate_atm_s_keys(state: Dict[str, Any]) -> Dict[str, Any]:
    """Map the ``ATMS`` key layout onto the ``AtmSEncoder`` layout.

    The source layout splits the encoder into ``ATMS.encoder``
    (ChannelTransformer) and ``ATMS.temporal_spatial`` as sibling modules; here
    the temporal convolution is part of the encoder, so both live inside
    ``OnlyClipModel.encoder`` and the keys gain one level:

        ``encoder.<X>``          -> ``encoder.encoder.<X>``
        ``temporal_spatial.<X>`` -> ``encoder.temporal_spatial.<X>``

    Keys of other encoders pass through unchanged; the strict check still runs
    after migration.
    """
    migrated: Dict[str, Any] = {}
    for key, value in state.items():
        if key.startswith("temporal_spatial."):
            migrated["encoder." + key] = value
        elif key.startswith("encoder."):
            migrated["encoder.encoder." + key[len("encoder."):]] = value
        else:
            migrated[key] = value
    return migrated


def build_model_from_config(model_config: Dict[str, Any], *,
                            subject_id: str | None = None) -> OnlyClipModel:
    """Build the framework model from the checkpoint's ``model_config``."""
    if "encoder" not in model_config:
        raise ValueError("model_config is missing 'encoder'")
    encoder_name = str(model_config["encoder"])
    enc_cfg = dict(model_config.get("encoder_config") or {})
    n_chans = int(enc_cfg.get("n_chans", 63))
    n_samples = int(enc_cfg.get("n_samples", 250))
    if subject_id is not None:
        enc_cfg.setdefault("subject_id", subject_id)
    encoder = encoder_registry.build(
        encoder_name, n_chans=n_chans, n_samples=n_samples, config=enc_cfg)
    return OnlyClipModel(encoder)


def load_only_clip_checkpoint(
    checkpoint_path: str | Path,
    *,
    subject_id: str | None = None,
    expected_type: str = "atm_generation",
) -> Tuple[OnlyClipModel, Dict[str, Any]]:
    """Load a framework checkpoint and return ``(model, payload)``."""
    resolved = Path(checkpoint_path).expanduser().resolve()
    payload = torch.load(resolved, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_state" not in payload:
        raise ValueError(f"Invalid framework checkpoint: {resolved}")
    if payload.get("artifact_type") != expected_type:
        raise ValueError(
            f"Checkpoint {resolved} is {payload.get('artifact_type')!r}, "
            f"expected {expected_type!r}")
    if bool(payload.get("derived_inputs_used", True)):
        raise ValueError(
            f"Checkpoint used forbidden external derived inputs: {resolved}")

    config = payload.get("config") or {}
    subject = subject_id or config.get("subject_id")
    model = build_model_from_config(payload["model_config"], subject_id=subject)




    layout = str(payload.get("state_layout", "v2"))
    if layout not in ("v2", "v3"):
        raise ValueError(
            f"Checkpoint {resolved} declares unknown state_layout {layout!r}")
    state = dict(payload["model_state"])
    if layout == "v2" and str(payload["model_config"].get("encoder")) == "atm_s":
        state = _migrate_atm_s_keys(state)



    old_head = sorted(
        key for key in state
        if key.startswith("projector.")
        and key not in ("projector.weight", "projector.bias"))
    if old_head:
        raise RuntimeError(
            "checkpoint uses the old ATMProjector head; the new Only-CLIP "
            f"pipeline requires retraining (offending keys: {old_head[:5]})")
    ignored = {k: state.pop(k) for k in list(state)
               if k.startswith(_IGNORED_PREFIXES)}
    if ignored:

        unexpected = [k for k in ignored if not k.startswith(("subject_wise_linear.",))]
        if unexpected:
            raise RuntimeError(
                f"refusing to ignore unexpected checkpoint entries: {unexpected}")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "checkpoint does not match the v3 framework model: "
            f"missing={missing[:5]} unexpected={unexpected[:5]}")
    return model, payload


__all__ = ["build_model_from_config", "load_only_clip_checkpoint"]
