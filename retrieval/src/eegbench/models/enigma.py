"""ENIGMA task-specific model (arXiv:2602.10361).

Encoder = per-subject temporal alignment + spatio-temporal CNN, following the
released ENIGMA code order.  The output head is the paper's ``MLP_Projector``
rebuilt at the benchmark target embedding dimension.
"""

from __future__ import annotations

import torch
from einops.layers.torch import Rearrange
from torch import Tensor, nn

from neuraltrain.models.base import BaseBrainModelConfig


class EnigmaEncoder(nn.Module):
    def __init__(
        self,
        n_chans: int,
        n_samples: int,
        emb_size: int = 4,
        num_subjects: int = 0,
    ):
        super().__init__()
        self.n_chans = int(n_chans)
        self.n_samples = int(n_samples)
        self.emb_size = int(emb_size)
        self.num_subjects = int(num_subjects)


        self.subject_wise_linear = nn.ModuleList(
            [nn.Linear(self.n_samples, self.n_samples) for _ in range(self.num_subjects)]
        )
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, 40, (1, 5), stride=(1, 1)),
            nn.AvgPool2d((1, 17), (1, 5)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Conv2d(40, 40, (self.n_chans, 1), stride=(1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Dropout(0.5),
        )
        self.projection = nn.Sequential(
            nn.Conv2d(40, self.emb_size, (1, 1), stride=(1, 1)),
            Rearrange("b e (h) (w) -> b (h w) e"),
        )
        n_tokens = (self.n_samples - 21) // 5 + 1
        if n_tokens <= 0:
            raise ValueError(
                f"ENIGMA: n_samples={n_samples} is too short "
                f"(temporal tokens={n_tokens})"
            )
        self.feature_dim = self.emb_size * n_tokens

    def forward(self, x: Tensor, subject_ids: Tensor | None = None) -> Tensor:
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.n_chans, self.n_samples):
            raise ValueError(
                f"ENIGMA expects [batch, {self.n_chans}, {self.n_samples}], "
                f"got {tuple(x.shape)}"
            )
        if self.num_subjects:
            if subject_ids is None:
                if self.num_subjects != 1:
                    raise ValueError("ENIGMA needs subject_ids for multi-subject batches")
                subject_ids = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
            subject_ids = subject_ids.to(device=x.device, dtype=torch.long)
            aligned = torch.empty_like(x)
            for subject in torch.unique(subject_ids).tolist():
                if subject < 0 or subject >= self.num_subjects:
                    raise IndexError(
                        f"subject id {subject} outside [0, {self.num_subjects})"
                    )
                rows = subject_ids == subject
                aligned[rows] = self.subject_wise_linear[subject](x[rows])
            x = aligned
        x = self.tsconv(x.unsqueeze(1))
        x = self.projection(x)
        return x.flatten(start_dim=1)


class ResidualAdd(nn.Module):
    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn

    def forward(self, x: Tensor) -> Tensor:
        return x + self.fn(x)


class MLPProjector(nn.Sequential):
    """The paper's ``MLP_Projector`` at the benchmark target dimension."""

    def __init__(self, embedding_dim: int, proj_dim: int, drop_proj: float = 0.5):
        super().__init__(
            nn.Linear(embedding_dim, proj_dim),
            ResidualAdd(
                nn.Sequential(
                    nn.GELU(),
                    nn.Linear(proj_dim, proj_dim),
                    nn.Dropout(drop_proj),
                )
            ),
            nn.LayerNorm(proj_dim),
        )


class EnigmaModel(nn.Module):
    def __init__(
        self,
        *,
        n_chans: int,
        n_samples: int,
        n_outputs: int,
        num_subjects: int = 0,
        emb_size: int = 4,
        drop_proj: float = 0.5,
    ):
        super().__init__()
        self.encoder = EnigmaEncoder(
            n_chans=n_chans,
            n_samples=n_samples,
            emb_size=emb_size,
            num_subjects=num_subjects,
        )
        self.head = MLPProjector(
            embedding_dim=self.encoder.feature_dim,
            proj_dim=int(n_outputs),
            drop_proj=drop_proj,
        )

    def forward(self, eeg: Tensor, subject_ids: Tensor | None = None) -> Tensor:
        return self.head(self.encoder(eeg, subject_ids))


class ENIGMA(BaseBrainModelConfig):
    """Config for the ENIGMA task-specific model."""

    num_subjects: int = 0
    emb_size: int = 4
    drop_proj: float = 0.5

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
        frequency: float | None = None,
    ) -> nn.Module:
        if n_outputs is None:
            raise ValueError("ENIGMA is task-specific and requires n_outputs")
        return EnigmaModel(
            n_chans=n_spatial_locations,
            n_samples=n_temporal_samples,
            n_outputs=n_outputs,
            num_subjects=self.num_subjects,
            emb_size=self.emb_size,
            drop_proj=self.drop_proj,
        )


__all__ = ["ENIGMA", "EnigmaModel"]
