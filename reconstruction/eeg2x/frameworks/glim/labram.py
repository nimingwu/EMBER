"""GLIM with the EEG encoder replaced by LaBraM-base.

Prompts remain null and the GLIM aligner and Flan-T5 decoder are unchanged; the
pretrained LaBraM backbone is loaded from the benchmark-local ``outputs`` tree.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from eeg2x import sources
from eeg2x.paths import V2_TEXT_ROOT

from .core.glim import GLIM
from .core.modules import encoder_width

log = logging.getLogger(__name__)


class LaBraMEEGAdapter(nn.Module):
    """LaBraM-base backbone followed by a fixed token adapter.

    The EEG is transposed and chunked into LaBraM's ``(B, C, P, patch)`` layout.
    LaBraM returns the CLS token plus channel/time tokens; the CLS token is
    dropped and adaptive average pooling produces GLIM's EEG token sequence.
    """

    def __init__(self, pretrained_path: str, out_len: int = 96, out_dim: int = 256,
                 eeg_size: int = 2000, freeze_backbone: bool = False):
        super().__init__()
        from .third_party.labram.modeling_finetune import labram_base_patch200_200


        self.backbone = labram_base_patch200_200(EEG_size=eeg_size, init_values=0.1, num_classes=0)
        state = torch.load(pretrained_path, map_location="cpu", weights_only=False)
        state = state.get("model", state)
        student = {k[len("student."):]: v for k, v in state.items() if k.startswith("student.")}




        if "norm.weight" in student:
            student["fc_norm.weight"] = student["norm.weight"]
        if "norm.bias" in student:
            student["fc_norm.bias"] = student["norm.bias"]
        missing, unexpected = self.backbone.load_state_dict(student, strict=False)


        shape_errors = []
        own = self.backbone.state_dict()
        for k, v in student.items():
            if k in own and own[k].shape != v.shape:
                shape_errors.append((k, tuple(v.shape), tuple(own[k].shape)))
        if shape_errors:
            raise RuntimeError(f"LaBraM checkpoint shape mismatch: {shape_errors[:3]}")
        log.info("Loaded LaBraM-base: missing=%d unexpected=%d", len(missing), len(unexpected))
        if freeze_backbone:
            for p in self.backbone.parameters(): p.requires_grad_(False)
        self.proj = nn.Linear(200, out_dim)
        self.out_len = int(out_len)

    def forward(self, eeg: torch.Tensor, mask: Optional[torch.Tensor] = None, p=None, need_weights: bool = False):


        if mask is not None:
            eeg = eeg * mask.to(eeg.dtype).unsqueeze(-1)
        b, t, c = eeg.shape






        if t != 2000:
            raise ValueError(f"LaBraM adapter expects (B,2000,C), got {tuple(eeg.shape)}")
        x = eeg.transpose(1, 2).reshape(b, c, 10, 200)













        input_chans = list(range(c + 1))
        tokens = self.backbone(x, input_chans=input_chans, return_all_tokens=True)
        tokens = tokens[:, 1:, :]
        tokens = self.proj(tokens)
        pooled = F.adaptive_avg_pool1d(tokens.transpose(1, 2), self.out_len).transpose(1, 2)
        return pooled, {}


class GLIMLaBraMText(GLIM):
    """GLIM null-prompt model with a pretrained LaBraM EEG encoder."""

    def __init__(self, labram_pretrained: str | None = None,
                 freeze_labram: bool = False, **kwargs):
        if labram_pretrained is None:
            labram_pretrained = str(V2_TEXT_ROOT / sources.text_labram_default())


        kwargs.setdefault("input_eeg_len", 2000)
        kwargs.setdefault("hidden_eeg_len", 96)
        kwargs.setdefault("input_dim", 128)
        kwargs.setdefault("hidden_dim", 256)
        kwargs.setdefault("use_null_prompt", True)





        kwargs["input_dim"] = encoder_width(
            int(kwargs["input_dim"]), int(kwargs.get("num_heads", 8)))
        super().__init__(**kwargs)
        path = Path(labram_pretrained)
        if not path.is_absolute(): path = Path(__file__).resolve().parent.parent / path
        if not path.exists(): raise FileNotFoundError(f"Missing benchmark-local LaBraM weight: {path}")
        self.eeg_encoder = LaBraMEEGAdapter(str(path), out_len=96, out_dim=256,
                                            eeg_size=2000, freeze_backbone=freeze_labram)
        self.labram_pretrained = str(path)
        self.freeze_labram = bool(freeze_labram)
        self.save_hyperparameters(logger=True)


__all__ = ["LaBraMEEGAdapter", "GLIMLaBraMText"]
