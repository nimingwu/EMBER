"""REVE electrode position bank.

The bank is a table of 3-D electrode coordinates in mne ``standard_1005``
metres, which is why :func:`channel_positions` can fall back to mne for the
montage names the bank lacks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence

from eeg2x import sources

import torch
















POSITION_ALIASES: Dict[str, str] = {
    "CB1": "POO7", "CB2": "POO8",
    "O9": "I1", "O10": "I2",
}

BANK_DIR = Path(__file__).resolve().parent
POSITIONS_JSON = BANK_DIR / "reve_positions.json"
POSITIONS_WEIGHTS = sources.video_checkpoint("reve_positions")


def _alias(name: str) -> str:
    return POSITION_ALIASES.get(str(name).upper(), name)


class RevePositionBank:
    """Name -> (x, y, z) electrode-coordinate lookup."""

    def __init__(self, embedding: torch.Tensor, position_names: Sequence[str]):
        if embedding.shape != (len(position_names), 3):
            raise ValueError(
                f"position bank embedding {tuple(embedding.shape)} does not "
                f"match the {len(position_names)} declared names"
            )
        self.embedding = embedding.float()
        self.position_names = list(position_names)
        self.mapping = {name: i for i, name in enumerate(self.position_names)}

    @classmethod
    def from_release(cls, positions_json: Path = POSITIONS_JSON,
                     weights: Path = POSITIONS_WEIGHTS) -> "RevePositionBank":
        from safetensors.torch import load_file

        if not positions_json.is_file():
            raise FileNotFoundError(f"missing {positions_json}")
        if not weights.is_file():
            raise FileNotFoundError(f"missing {weights}")
        names = json.loads(positions_json.read_text(encoding="utf-8"))
        embedding = load_file(str(weights))["embedding"]
        return cls(embedding, names)

    def forward(self, channel_names: Sequence[str]) -> torch.Tensor:
        return self.embedding[self._indices(channel_names)]

    def _indices(self, channel_names: Sequence[str]) -> List[int]:
        return [self.mapping[_alias(name)] for name in channel_names]

    def channel_positions(self, channel_names: Sequence[str]) -> torch.Tensor:
        """Coordinates for ``channel_names``, in the order given.

        Raises when a name is missing from both the bank and the mne fallback.
        """

        missing = [n for n in channel_names if _alias(n) not in self.mapping]
        extra = None
        if missing:
            extra = _mne_positions(missing)
        rows = []
        for index, name in enumerate(channel_names):
            key = _alias(name)
            if key in self.mapping:
                rows.append(self.embedding[self.mapping[key]])
            else:
                rows.append(extra[name])
        return torch.stack(rows) if rows else torch.zeros(0, 3)

    def has_all(self, channel_names: Sequence[str]) -> bool:
        return all(_alias(n) in self.mapping for n in channel_names)


def _mne_positions(channel_names: Sequence[str]) -> Dict[str, torch.Tensor]:
    """Coordinates for names absent from the bank, from mne standard_1005."""

    import mne

    montage = mne.channels.make_standard_montage("standard_1005")
    ch_pos = montage.get_positions()["ch_pos"]
    out: Dict[str, torch.Tensor] = {}
    still_missing = []
    for name in channel_names:
        key = _alias(name)
        if key not in ch_pos:
            still_missing.append(name)
            continue
        out[name] = torch.tensor(ch_pos[key], dtype=torch.float32)
    if still_missing:
        raise KeyError(
            f"no 3-D position for {still_missing}: absent from the REVE "
            "position bank and from mne standard_1005"
        )
    return out
