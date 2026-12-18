"""ENIGMA spatio-temporal CNN encoder."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import torch
from einops.layers.torch import Rearrange
from torch import Tensor, nn

from .base import EncoderSpec



N_CHANNELS = 63
N_TIMES = 250





ENIGMA_EMB_SIZE = 4
ENIGMA_CONV1_KERNEL = (1, 5)
ENIGMA_POOL1_KERNEL = (1, 17)
ENIGMA_POOL1_STRIDE = (1, 5)


class EnigmaEncoder(nn.Module):
    """EEG-side spatio-temporal CNN of ENIGMA.

    Layer sequence: Conv2d -> AvgPool2d -> BatchNorm -> ELU -> channel Conv2d ->
    BatchNorm -> ELU -> Dropout -> pointwise Conv2d -> flattened tokens, with
    ``feature_dim = emb_size * n_tokens``.

    When ``subjects`` is non-empty, a per-subject temporal alignment layer
    ``subject_wise_linear`` (``nn.Linear(T, T)``, mixing along the time axis) is
    applied. ``subject_ids`` routes each row of the batch to its subject; a single
    registered subject applies to the whole batch. ModuleDict keys use indices
    (``subject_0``) because PyTorch module names may not contain ".".
    """

    def __init__(self, n_chans: int = N_CHANNELS, n_samples: int = N_TIMES,
                 subjects: Optional[Sequence[str]] = None,
                 emb_size: int = ENIGMA_EMB_SIZE):
        super().__init__()
        self.n_chans = int(n_chans)
        self.n_samples = int(n_samples)
        self.emb_size = int(emb_size)
        self.subjects = tuple(str(subject) for subject in (subjects or ()))

        self.subject_index = {
            subject: f"subject_{position}"
            for position, subject in enumerate(self.subjects)}
        self.subject_wise_linear = nn.ModuleDict({
            self.subject_index[subject]: nn.Linear(self.n_samples, self.n_samples)
            for subject in self.subjects})
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, 40, ENIGMA_CONV1_KERNEL, stride=(1, 1)),
            nn.AvgPool2d(ENIGMA_POOL1_KERNEL, ENIGMA_POOL1_STRIDE),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Conv2d(40, 40, (self.n_chans, 1), stride=(1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Dropout(0.5),
        )
        self.projection = nn.Sequential(
            nn.Conv2d(40, self.emb_size, (1, 1), stride=(1, 1)),
            Rearrange('b e (h) (w) -> b (h w) e'),
        )
        n_tokens = (self.n_samples - 21) // 5 + 1
        if n_tokens <= 0:
            raise ValueError(
                f"EnigmaEncoder: n_samples={n_samples} too short "
                f"(temporal tokens={n_tokens} ≤ 0)")
        self.feature_dim = self.emb_size * n_tokens

    def forward(self, x: torch.Tensor,
                subject_ids: Optional[Sequence[str]] = None) -> torch.Tensor:

        if x.ndim != 3 or tuple(x.shape[1:]) != (self.n_chans, self.n_samples):
            raise ValueError(
                f"ENIGMA expects [batch, {self.n_chans}, {self.n_samples}], "
                f"got {tuple(x.shape)}")
        if self.subject_wise_linear:
            x = self._align_subjects(x, subject_ids)
        x = x.unsqueeze(1)
        x = self.tsconv(x)
        x = self.projection(x)
        return x.flatten(1)

    def _align_subjects(self, x: torch.Tensor,
                        subject_ids: Optional[Sequence[str]]) -> torch.Tensor:
        """Per-subject linear alignment, grouped by subject and applied as block
        matmuls."""
        if subject_ids is None:
            if len(self.subjects) != 1:
                raise ValueError(
                    "EnigmaEncoder was built with "
                    f"{len(self.subjects)} subjects; forward needs explicit "
                    "subject_ids (the encoder contract carries none)")
            return self.subject_wise_linear[self.subject_index[self.subjects[0]]](x)
        requested = [str(subject) for subject in subject_ids]
        if len(requested) != x.shape[0]:
            raise ValueError(
                f"subject_ids has {len(requested)} entries for a batch of "
                f"{x.shape[0]}")
        aligned = torch.empty_like(x)
        for subject in dict.fromkeys(requested):
            if subject not in self.subject_index:
                raise KeyError(
                    f"subject {subject!r} was not registered; known: "
                    f"{list(self.subjects)}")
            rows = [index for index, value in enumerate(requested)
                    if value == subject]
            selector = torch.as_tensor(rows, device=x.device)
            aligned = aligned.index_copy(
                0, selector,
                self.subject_wise_linear[self.subject_index[subject]](
                    x.index_select(0, selector)))
        return aligned




_CONFIG_KEYS = ("subjects", "emb_size")


def _builder(*, n_chans: int, n_samples: int, config: dict) -> nn.Module:
    kwargs = {k: config[k] for k in _CONFIG_KEYS if k in config}
    return EnigmaEncoder(n_chans=n_chans, n_samples=n_samples, **kwargs)


SPEC = EncoderSpec(
    name="enigma_cnn",
    builder=_builder,
    feature_dim=None,
    required_packages=(),
    needs_channel_names=False,
    h5_encoder="atm_s",
    description="ENIGMA spatio-temporal CNN, trained from scratch; optional "
                "per-subject temporal alignment via subjects.",
)
