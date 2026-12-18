"""
EEG encoder registry — swappable encoders (model slots)
=======================================================
Decouples the "EEG encoder" from the model into an independently registrable
component, so any model can use any encoder through build_encoder(), for
example:

    NICERetrieval(encoder="eegnet")      # NICE model x EEGNet encoder
    EEGNetRetrieval(encoder="tsconv")    # EEGNet model x TSConv encoder
    --encoder conformer                  # specified on the CLI

Encoder contract (honoured by all encoders):
  - construction:  Encoder(n_chans=..., n_samples=..., **kwargs)
  - output:  forward(x: (B, C, T)) → (B, feature_dim)  flattened feature vector
  - attribute:  feature_dim  int  output feature dimension (the projection head
    builds its first Linear layer from it)

Backbones: tsconv (NICE TSConv), eegnet (EEGNet-8,2), conformer (EEG-Conformer),
labram (pretrained LaBraM without the probe).
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from einops.layers.torch import Rearrange
    from einops import rearrange
except ImportError:
    raise ImportError("PyTorch + einops required. pip install torch einops")

log = logging.getLogger("encoders")





N_CHANNELS = 63
N_TIMES = 250
NICE_FEATURE_DIM = 1440
CONFORMER_FEATURE_DIM = 440
CONV_K = 40
EMB_SIZE = 40
DEPTH = 6
NUM_HEADS = 10


LABRAM_PRETRAINED = "braindecode/labram-pretrained"
LABRAM_N_TIMES = 3000
LABRAM_N_CHANS = 128
LABRAM_PATCH_SIZE = 200
LABRAM_EMBED_DIM = 200


_CH_MAP_PATH = Path(__file__).resolve().parent / "channel_mappings" / "labram.json"






class TSConvEncoder(nn.Module):
    """TSConv backbone over ``(B, C, T)`` inputs, producing flattened features.

    temporal conv → avg pool → BN → ELU → spatial conv → BN → ELU → Dropout
    """

    def __init__(self, n_chans: int = N_CHANNELS, n_samples: int = N_TIMES):
        super().__init__()

        self.tsconv = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            nn.AvgPool2d((1, 51), (1, 5)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Conv2d(40, 40, (n_chans, 1), (1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Dropout(0.5),
        )
        self.projection = nn.Sequential(
            nn.Conv2d(40, 40, (1, 1), stride=(1, 1)),
            Rearrange('b e (h) (w) -> b (h w) e'),
        )


        n_tokens = (n_samples - 25 + 1 - 51) // 5 + 1
        self.feature_dim = 40 * n_tokens
        if self.feature_dim <= 0:
            raise ValueError(
                f"TSConvEncoder: n_samples={n_samples} too short "
                f"(temporal tokens={n_tokens} ≤ 0)")

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x = x.unsqueeze(1)
        x = self.tsconv(x)
        x = self.projection(x)
        return x.flatten(1)






class EEGNetEncoder(nn.Module):
    """EEGNet-8,2 backbone — outputs flattened features.

      Block1: Conv2D → DepthwiseConv2D → ELU → AvgPool → Dropout
      Block2: SeparableConv2D → ELU → AvgPool → Dropout → Flatten

    The max_norm constraints are applied by the training loop
    (``eegnet_speech.apply_max_norm_constraints``).
    """

    def __init__(self, n_chans: int = N_CHANNELS, n_samples: int = N_TIMES,
                 F1: int = 8, D: int = 2, F2: int = 16,
                 kern_length: int = 64, dropout_rate: float = 0.25):
        super().__init__()
        self.F1, self.D, self.F2 = F1, D, F2


        self.conv1 = nn.Conv2d(1, F1, (1, kern_length), padding="same", bias=False)
        self.bn1 = nn.BatchNorm2d(F1)


        self.depthwise = nn.Conv2d(F1, D * F1, (n_chans, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(D * F1)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(dropout_rate)


        self.depthwise2 = nn.Conv2d(D * F1, D * F1, (1, 16),
                                    groups=D * F1, padding="same", bias=False)
        self.pointwise = nn.Conv2d(D * F1, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(dropout_rate)

        self.feature_dim = F2 * (n_samples // 32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, T) → (B, feature_dim)"""
        x = x.unsqueeze(1)

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.depthwise(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.pool1(x)
        x = self.drop1(x)

        x = self.depthwise2(x)
        x = self.pointwise(x)
        x = self.bn3(x)
        x = F.elu(x)
        x = self.pool2(x)
        x = self.drop2(x)

        return x.flatten(1)






class ConvModule(nn.Module):
    """Conformer convolution module.

    temporal conv(padding='valid') → spatial conv → BN → ELU → AvgPool → Dropout → project
    """

    def __init__(self, n_chans: int = N_CHANNELS, emb_size: int = EMB_SIZE):
        super().__init__()
        self.shallownet = nn.Sequential(
            nn.Conv2d(1, CONV_K, (1, 25), (1, 1)),
            nn.Conv2d(CONV_K, CONV_K, (n_chans, 1), (1, 1)),
            nn.BatchNorm2d(CONV_K),
            nn.ELU(),
            nn.AvgPool2d((1, 75), (1, 15)),
            nn.Dropout(0.5),
        )
        self.projection = nn.Sequential(
            nn.Conv2d(CONV_K, emb_size, (1, 1), stride=(1, 1)),
            Rearrange('b e (h) (w) -> b (h w) e'),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x = self.shallownet(x)
        x = self.projection(x)
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size: int = EMB_SIZE, num_heads: int = NUM_HEADS,
                 dropout: float = 0.5):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = rearrange(self.queries(x), "b n (h d) -> b h n d", h=self.num_heads)
        k = rearrange(self.keys(x),    "b n (h d) -> b h n d", h=self.num_heads)
        v = rearrange(self.values(x),  "b n (h d) -> b h n d", h=self.num_heads)
        energy = torch.einsum('bhqd,bhkd->bhqk', q, k)
        scaling = self.emb_size ** 0.5
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)
        out = torch.einsum('bhal,bhlv->bhav', att, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.projection(out)


class FeedForwardBlock(nn.Module):
    def __init__(self, emb_size: int = EMB_SIZE, expansion: int = 4,
                 drop_p: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, emb_size: int = EMB_SIZE, num_heads: int = NUM_HEADS,
                 dropout: float = 0.5, forward_drop_p: float = 0.5):
        super().__init__()
        self.norm1 = nn.LayerNorm(emb_size)
        self.attn = MultiHeadAttention(emb_size, num_heads, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(emb_size)
        self.ffn = FeedForwardBlock(emb_size, expansion=4, drop_p=forward_drop_p)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.norm1(x)))
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x


class ConformerEncoder(nn.Module):
    """EEG-Conformer backbone: conv module + transformer blocks.
    Output: flattened features.
    """

    def __init__(self, n_chans: int = N_CHANNELS, n_samples: int = N_TIMES):
        super().__init__()
        self.conv = ConvModule(n_chans, EMB_SIZE)
        self.transformer = nn.Sequential(*[
            TransformerEncoderBlock(EMB_SIZE, NUM_HEADS) for _ in range(DEPTH)
        ])


        n_tokens = (n_samples - 25 + 1 - 75) // 15 + 1
        self.feature_dim = EMB_SIZE * n_tokens
        if self.feature_dim <= 0:
            raise ValueError(
                f"ConformerEncoder: n_samples={n_samples} too short "
                f"(temporal tokens={n_tokens} ≤ 0)")

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x = x.unsqueeze(1)
        x = self.conv(x)
        x = self.transformer(x)
        return x.flatten(1)






def _adapt_pretrained_dimensions(model: nn.Module, n_times: int) -> Tuple[int, int]:
    """Adapt a pretrained LaBraM to a different ``n_times``.

    Pads or truncates the input so it divides into whole patches, resizes
    ``temporal_embedding`` to the new patch count and updates the
    ``patch_embed`` metadata. Returns ``(pad_right, truncate_right)``.
    """
    for attr in ("patch_size", "n_times", "patch_embed"):
        if not hasattr(model, attr):
            raise AttributeError(
                f"braindecode Labram has no attribute {attr!r} — braindecode "
                f"internal layout changed?"
            )
    patch_embed_first = model.patch_embed[0]
    if not hasattr(patch_embed_first, "n_patchs"):
        raise AttributeError("model.patch_embed[0] has no 'n_patchs'")

    patch_size: int = model.patch_size
    pad_right = truncate_right = 0
    if n_times < patch_size:
        pad_right = patch_size - n_times
    elif n_times % patch_size != 0:
        truncate_right = n_times % patch_size
    effective_n_times = n_times + pad_right - truncate_right

    actual_n_patches = effective_n_times // patch_size
    pretrained_n_patches: int = patch_embed_first.n_patchs

    if actual_n_patches != pretrained_n_patches:
        log.info(f"Adapting pretrained LaBraM from n_times={model.n_times} "
                 f"({pretrained_n_patches} patches) to n_times={effective_n_times} "
                 f"({actual_n_patches} patches)")
        if hasattr(model, "temporal_embedding"):
            if actual_n_patches < pretrained_n_patches:
                n_keep = actual_n_patches + 1
                model.temporal_embedding = nn.Parameter(
                    model.temporal_embedding.data[:, :n_keep, :])
            else:
                old_emb = model.temporal_embedding.data
                cls_token = old_emb[:, :1, :]
                patch_tokens = old_emb[:, 1:, :].permute(0, 2, 1)
                patch_tokens = F.interpolate(
                    patch_tokens, size=actual_n_patches, mode="linear",
                    align_corners=False).permute(0, 2, 1)
                model.temporal_embedding = nn.Parameter(
                    torch.cat([cls_token, patch_tokens], dim=1))
        model._n_times = effective_n_times
        model.n_path = actual_n_patches
        patch_embed_first.n_patchs = actual_n_patches
        patch_embed_first.n_times = effective_n_times

    return pad_right, truncate_right


def _load_channel_mapping() -> Dict[str, str]:
    """labram.json: numeric easycap channel name → canonical LABRAM_CHANNEL_ORDER name."""
    with open(_CH_MAP_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


class LabramChannelWrapper(nn.Module):
    """Channel-name wrapper: numeric easycap names → LaBraM canonical names.

    Every channel name is mapped through ``labram.json`` and forwarded as
    ``ch_names`` together with the stored pad/truncate widths.
    """

    def __init__(self, model: nn.Module, union_ch_names: List[str],
                 pad_right: int = 0, truncate_right: int = 0):
        super().__init__()
        self.model = model
        self._pad_right = pad_right
        self._truncate_right = truncate_right
        ch_map = _load_channel_mapping()
        self._labram_names: List[str] = [
            ch_map.get(name, name) for name in union_ch_names]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._pad_right > 0:
            x = F.pad(x, (0, self._pad_right))
        elif self._truncate_right > 0:
            x = x[..., :x.shape[-1] - self._truncate_right]
        return self.model(x, ch_names=self._labram_names,
                          return_all_tokens=True)


class Mean(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=self.dim)


class LabramEncoder(nn.Module):
    """Pretrained LaBraM encoder (without the probe) → ``(B, LABRAM_EMBED_DIM)``.

    forward: ``(B, C, T)`` → Labram(return_all_tokens) → ``(B, n_tokens, D)``
             → Mean(dim=1) → ``(B, D)``

    ``channel_names`` is required because position embeddings are selected by
    channel name; in another model's encoder slot it is supplied by that model
    from h5/checkpoint.
    """

    def __init__(self, n_chans: int = 60, n_samples: int = 600,
                 channel_names: Optional[List[str]] = None):
        super().__init__()
        if channel_names is None:
            raise ValueError(
                "LabramEncoder requires channel_names (easycap numeric channel names) — "
                "braindecode selects position embeddings by name; supply them from "
                "the downstream model's h5/checkpoint"
            )
        from braindecode.models import Labram


        model = Labram.from_pretrained(
            LABRAM_PRETRAINED,
            n_times=LABRAM_N_TIMES, n_chans=LABRAM_N_CHANS, n_outputs=0,
        )

        pad_right, truncate_right = _adapt_pretrained_dimensions(model, n_samples)

        if channel_names is not None:
            model = LabramChannelWrapper(
                model, channel_names, pad_right, truncate_right)
        self.wrapped = model
        self.mean_pool = Mean(dim=1)
        self.feature_dim = LABRAM_EMBED_DIM

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.wrapped(x)
        return self.mean_pool(out)














from .pretrained.encoders_pretrained import (
    PRETRAINED_ENCODER_REGISTRY,
    LabramOfficialEncoder,
    LunaEncoder,
    ReveEncoder,
)

def _build_eegvid_nice(n_chans: int, n_samples: int, **kwargs: Any) -> nn.Module:
    """EEGVid's modified-NICE encoder, imported lazily.

    The lazy import keeps ``torch_geometric`` a soft dependency of this module.
    """

    from .eegvid.encoder import EEGVidEncoder

    return EEGVidEncoder(n_chans=n_chans, n_samples=n_samples, **kwargs)


ENCODER_REGISTRY: Dict[str, Dict[str, Any]] = {
    "tsconv": {
        "builder": TSConvEncoder,
        "extra_kwargs": (),
        "description": "NICE TSConv, feature_dim=1440",
    },
    "eegnet": {
        "builder": EEGNetEncoder,
        "extra_kwargs": ("F1", "D", "F2", "kern_length", "dropout_rate"),
        "description": "EEGNet-8,2, "
                       "feature_dim = F2 * (n_samples // 32)",
    },
    "conformer": {
        "builder": ConformerEncoder,
        "extra_kwargs": (),
        "description": "EEG-Conformer, feature_dim=440",
    },





    "labram_braindecode": {
        "builder": LabramEncoder,
        "extra_kwargs": ("channel_names",),
        "description": "Pretrained LaBraM minus probe, "
                       "braindecode implementation, feature_dim=200; "
                       "requires channel_names",
    },
    "eegvid_nice": {
        "builder": _build_eegvid_nice,
        "extra_kwargs": ("feature_dim", "emb_size", "gat_dropout", "conv_dropout"),
        "description": "EEGVid's modified NICE encoder (arXiv:2505.21385): "
                       "channel GAT -> temporal conv -> linear, unit-normalised, "
                       "feature_dim=1024. Randomly initialised -- the paper "
                       "releases no weights -- so it must be trained.",
    },
}





ENCODER_REGISTRY.update(PRETRAINED_ENCODER_REGISTRY)


def build_encoder(name: str, n_chans: int, n_samples: int,
                  config: Optional[Dict[str, Any]] = None,
                  **extra: Any) -> nn.Module:
    """Build an encoder from the registry.

    ``n_chans`` and ``n_samples`` are required; encoder-specific parameters are
    read from the ``extra_kwargs`` that encoder declares in ENCODER_REGISTRY.
    Priority: explicit ``**extra`` > ``config`` dict > encoder class defaults.
    Raises ``KeyError`` for an unknown encoder name.
    """
    if name not in ENCODER_REGISTRY:
        raise KeyError(
            f"Unknown encoder '{name}'. Available: {list_encoders()}"
        )
    entry = ENCODER_REGISTRY[name]
    kwargs: Dict[str, Any] = {"n_chans": n_chans, "n_samples": n_samples}
    if isinstance(config, dict):
        for k in entry["extra_kwargs"]:
            if k in config:
                kwargs[k] = config[k]
    for k in entry["extra_kwargs"]:
        if k in extra:
            kwargs[k] = extra[k]
    return entry["builder"](**kwargs)


def list_encoders() -> List[str]:
    return list(ENCODER_REGISTRY.keys())






TSConvBackbone = TSConvEncoder
EEGNetBackbone = EEGNetEncoder
ConformerBackbone = ConformerEncoder

__all__ = [
    "build_encoder", "list_encoders", "ENCODER_REGISTRY",
    "TSConvEncoder", "EEGNetEncoder", "ConformerEncoder", "LabramEncoder",
    "TSConvBackbone", "EEGNetBackbone", "ConformerBackbone",
    "ConvModule", "MultiHeadAttention", "FeedForwardBlock",
    "TransformerEncoderBlock", "Mean",
    "LabramChannelWrapper", "LabramEncoder",
    "_adapt_pretrained_dimensions", "_load_channel_mapping",
    "N_CHANNELS", "N_TIMES", "NICE_FEATURE_DIM", "CONFORMER_FEATURE_DIM",
    "LABRAM_PRETRAINED", "LABRAM_N_TIMES", "LABRAM_N_CHANS",
    "LABRAM_PATCH_SIZE", "LABRAM_EMBED_DIM",
]
