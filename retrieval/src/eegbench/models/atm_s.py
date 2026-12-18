"""ATM-S task-specific model (arXiv:2403.07721).

The encoder is the paper's channel Transformer + temporal-spatial convolution;
the output head is the paper's ``Proj_eeg`` rebuilt at the benchmark target
embedding dimension.  Source code follows the released EEG_Image_decode
repository (MIT), pinned by ``eegbench.config.UPSTREAM_COMMITS["ATM"]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from einops.layers.torch import Rearrange
from torch import Tensor, nn

from neuraltrain.models.base import BaseBrainModelConfig


@dataclass(frozen=True)
class ATMConfig:
    task_name: str = "classification"
    seq_len: int = 250
    pred_len: int = 250
    output_attention: bool = False
    d_model: int = 250
    embed: str = "timeF"
    freq: str = "h"
    dropout: float = 0.25
    factor: int = 1
    n_heads: int = 4
    e_layers: int = 1
    d_ff: int = 256
    activation: str = "gelu"
    enc_in: int = 63


def _atm_heads(n_samples: int) -> int:
    """Released ATM-S head count: 4 at the paper's 250-sample geometry, else 2."""
    return 4 if int(n_samples) == 250 else 2


class ChannelTransformer(nn.Module):
    """Channel-wise Transformer with the released subject-token behaviour."""

    def __init__(self, config: ATMConfig, num_subjects: int = 10):
        super().__init__()
        from .atm_layers.Embed import DataEmbedding
        from .atm_layers.SelfAttention_Family import AttentionLayer, FullAttention
        from .atm_layers.Transformer_EncDec import Encoder, EncoderLayer

        self.n_chans = int(config.enc_in)
        self.enc_embedding = DataEmbedding(
            config.seq_len,
            config.d_model,
            config.embed,
            config.freq,
            config.dropout,
            joint_train=False,
            num_subjects=num_subjects,
        )
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False,
                            config.factor,
                            attention_dropout=config.dropout,
                            output_attention=config.output_attention,
                        ),
                        config.d_model,
                        config.n_heads,
                    ),
                    config.d_model,
                    config.d_ff,
                    dropout=config.dropout,
                    activation=config.activation,
                )
                for _ in range(config.e_layers)
            ],
            norm_layer=nn.LayerNorm(config.d_model),
        )

    def forward(self, eeg: Tensor, subject_ids: Tensor) -> Tensor:
        encoded = self.enc_embedding(eeg, None, subject_ids)
        encoded, _ = self.encoder(encoded, attn_mask=None)

        return encoded[:, : self.n_chans, :]


class TemporalSpatialConv(nn.Module):
    def __init__(self, n_chans: int = 63, n_samples: int = 250, embedding_size: int = 40):
        super().__init__()
        if n_chans < 1 or n_samples < 76:
            raise ValueError("ATM-S input is too short for the temporal-spatial branch")
        temporal_after_conv = n_samples - 25 + 1
        temporal_after_pool = (temporal_after_conv - 51) // 5 + 1
        if temporal_after_pool < 1:
            raise ValueError("ATM-S input is too short for the temporal-spatial pooling")
        self.output_dim = int(embedding_size * temporal_after_pool)
        self.network = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), stride=(1, 1)),
            nn.AvgPool2d((1, 51), (1, 5)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Conv2d(40, 40, (n_chans, 1), stride=(1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Conv2d(40, embedding_size, (1, 1), stride=(1, 1)),
            Rearrange("b e h w -> b (h w) e"),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.network(value.unsqueeze(1))


class ResidualAdd(nn.Module):
    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn

    def forward(self, x: Tensor) -> Tensor:
        return x + self.fn(x)


class ProjHead(nn.Sequential):
    """The paper's ``Proj_eeg`` with the output width set to the target dimension."""

    def __init__(self, input_dim: int, output_dim: int, drop_proj: float = 0.5):
        super().__init__(
            nn.Linear(input_dim, output_dim),
            ResidualAdd(
                nn.Sequential(
                    nn.GELU(),
                    nn.Linear(output_dim, output_dim),
                    nn.Dropout(drop_proj),
                )
            ),
            nn.LayerNorm(output_dim),
        )


class ATMSModel(nn.Module):
    def __init__(
        self,
        *,
        n_chans: int,
        n_samples: int,
        n_outputs: int,
        num_subjects: int = 10,
        dropout: float = 0.25,
        n_heads: int | None = None,
    ):
        super().__init__()
        config = ATMConfig(
            seq_len=int(n_samples),
            pred_len=int(n_samples),
            d_model=int(n_samples),
            dropout=float(dropout),
            n_heads=int(n_heads) if n_heads is not None else _atm_heads(int(n_samples)),
            enc_in=int(n_chans),
        )
        self.config = config
        self.n_chans = int(n_chans)
        self.n_samples = int(n_samples)
        self.encoder = ChannelTransformer(config, num_subjects=num_subjects)
        self.temporal_spatial = TemporalSpatialConv(
            n_chans=self.n_chans, n_samples=self.n_samples
        )
        self.head = ProjHead(self.temporal_spatial.output_dim, int(n_outputs))

    def forward(self, eeg: Tensor, subject_ids: Tensor | None = None) -> Tensor:
        if eeg.ndim != 3 or eeg.shape[1:] != (self.n_chans, self.n_samples):
            raise ValueError(
                f"ATM-S expects [batch, {self.n_chans}, {self.n_samples}], "
                f"got {tuple(eeg.shape)}"
            )
        if subject_ids is None:
            subject_ids = torch.zeros(eeg.shape[0], dtype=torch.long, device=eeg.device)
        subject_ids = subject_ids.to(device=eeg.device, dtype=torch.long)
        encoded = self.encoder(eeg, subject_ids)
        return self.head(self.temporal_spatial(encoded).flatten(start_dim=1))


class ATM_S(BaseBrainModelConfig):
    """Config for the ATM-S task-specific model."""

    num_subjects: int = 10
    dropout: float = 0.25
    n_heads: int | None = None

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
        frequency: float | None = None,
    ) -> nn.Module:
        if n_outputs is None:
            raise ValueError("ATM-S is task-specific and requires n_outputs")
        return ATMSModel(
            n_chans=n_spatial_locations,
            n_samples=n_temporal_samples,
            n_outputs=n_outputs,
            num_subjects=self.num_subjects,
            dropout=self.dropout,
            n_heads=self.n_heads,
        )


__all__ = ["ATM_S", "ATMSModel"]
