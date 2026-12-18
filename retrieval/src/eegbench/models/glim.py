"""GLIM EEG encoder as a 3D task-specific encoder (arXiv:2505.17099).

The encoder is GLIM's Q-former EEG encoder.  It keeps the model's 3D token
output (B, 96, 256); the Aligner is deliberately not used.  The benchmark's
``DownstreamWrapper`` (mean aggregation + linear probe) turns the token
sequence into the target-dimensional vector, exactly as it does for the
token-output foundation models.  Prompts are disabled by always feeding the
null prompt; the input mask is None, matching every existing task-specific
model (none of them receives ``valid_mask``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from neuraltrain.models.base import BaseBrainModelConfig

from .glim_modules import EEGEncoder, PromptEmbedder



_PROMPT_KEYS = {
    "task": ["<UNK>", "<NR>", "<TSR>"],
    "dataset": ["<UNK>", "ZuCo1", "ZuCo2"],
    "subject": ["<UNK>"] + [
        "ZAB", "ZDM", "ZDN", "ZGW", "ZJM", "ZJN", "ZJS", "ZKB", "ZKH", "ZKW",
        "ZMG", "ZPH", "YAC", "YAG", "YAK", "YDG", "YDR", "YFR", "YFS", "YHS",
        "YIS", "YLS", "YMD", "YMS", "YRH", "YRK", "YRP", "YSD", "YSL", "YTL",
    ],
}


class GLIMEncoderModel(nn.Module):
    """GLIM Q-former encoder with prompts fixed to the null condition."""

    def __init__(
        self,
        *,
        n_chans: int,
        n_samples: int,
        hidden_eeg_len: int = 96,
        hidden_dim: int = 256,
        n_in_blocks: int = 6,
        n_out_blocks: int = 6,
        num_heads: int = 8,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.n_chans = int(n_chans)
        self.n_samples = int(n_samples)
        self.num_heads = int(num_heads)


        self.padded_chans = (
            (self.n_chans + self.num_heads - 1) // self.num_heads
        ) * self.num_heads
        self.p_embedder = PromptEmbedder(
            dim=self.padded_chans,
            prompt_nums=(3, 3, 31),
            drop_probs=(1.0, 1.0, 1.0),
            prompt_keys=_PROMPT_KEYS,
        )
        self.eeg_encoder = EEGEncoder(
            in_len=self.n_samples,
            out_len=int(hidden_eeg_len),
            in_dim=self.padded_chans,
            out_dim=int(hidden_dim),
            task_embed_len=0,
            n_in_blocks=int(n_in_blocks),
            n_out_blocks=int(n_out_blocks),
            in_temporal_modulate=True,
            out_is_causal=True,
            num_heads=self.num_heads,
            mlp_ratio=int(mlp_ratio),
            dropout=float(dropout),
        )

    def forward(self, eeg: Tensor) -> Tensor:
        if eeg.ndim != 3 or eeg.shape[1] != self.n_chans:
            raise ValueError(
                f"GLIM expects [batch, {self.n_chans}, T], got {tuple(eeg.shape)}"
            )
        x = eeg.transpose(1, 2)
        if self.padded_chans > self.n_chans:
            x = F.pad(x, (0, self.padded_chans - self.n_chans))
        prompt_ids = torch.zeros((x.shape[0], 3), dtype=torch.long, device=x.device)
        prompt = self.p_embedder(prompt_ids, "src")
        out, _ = self.eeg_encoder(x, None, prompt)
        return out


class GLIM(BaseBrainModelConfig):
    """Encoder-only config; pair it with a DownstreamWrapper (mean + linear)."""

    hidden_eeg_len: int = 96
    hidden_dim: int = 256
    n_in_blocks: int = 6
    n_out_blocks: int = 6
    num_heads: int = 8
    mlp_ratio: int = 4
    dropout: float = 0.0

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
        frequency: float | None = None,
    ) -> nn.Module:
        if n_outputs is not None:
            raise ValueError(
                "GLIM is an encoder-only 3D model; it must be paired with a "
                "DownstreamWrapper (aggregation=mean, probe_config=linear)"
            )
        return GLIMEncoderModel(
            n_chans=n_spatial_locations,
            n_samples=n_temporal_samples,
            hidden_eeg_len=self.hidden_eeg_len,
            hidden_dim=self.hidden_dim,
            n_in_blocks=self.n_in_blocks,
            n_out_blocks=self.n_out_blocks,
            num_heads=self.num_heads,
            mlp_ratio=self.mlp_ratio,
            dropout=self.dropout,
        )


__all__ = ["GLIM", "GLIMEncoderModel"]
