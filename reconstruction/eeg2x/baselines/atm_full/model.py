"""ATM-S encoder wrapper that returns projected EEG embeddings."""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

from eeg2x import encoders as encoder_registry
from eeg2x.frameworks.only_clip.model import ATMProjector, ClipLoss


class ATMS(nn.Module):
    embedding_dim = 1024

    def __init__(self, num_subject_tokens: int = 10, *,
                 encoder: str = "atm_s",
                 encoder_config: dict | None = None):
        super().__init__()
        cfg = dict(encoder_config or {})
        if "subject_id" not in cfg:
            raise ValueError(
                "v3's ATMS shim needs encoder_config['subject_id'] (the encoder "
                "binds the subject at construction; v2 passed it on every forward)")
        self.encoder_name = str(encoder)
        self.encoder_config = cfg
        self.n_chans = int(cfg.get("n_chans", 63))
        self.n_samples = int(cfg.get("n_samples", 250))
        self.encoder = encoder_registry.build(
            self.encoder_name, n_chans=self.n_chans, n_samples=self.n_samples,
            config=cfg)
        self.projector = ATMProjector(input_dim=int(self.encoder.feature_dim))
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.loss_func = ClipLoss()

    def forward(self, eeg: Tensor, subject_ids: Tensor | None = None) -> Tensor:

        return self.projector(self.encoder(eeg))

    def checkpoint_model_config(self) -> dict:
        return {
            "encoder": self.encoder_name,
            "encoder_config": {**self.encoder_config,
                               "n_chans": self.n_chans,
                               "n_samples": self.n_samples},
        }

    def extra_repr(self) -> str:
        return f"encoder={self.encoder_name}"


__all__ = ["ATMS"]
