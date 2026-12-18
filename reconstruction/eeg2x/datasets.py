"""Dataset registry: subjects and preprocessing profiles per encoder.

A profile is the preprocessing contract for a (dataset, encoder) pair: the same
encoder reads differently shaped H5 files on different datasets. Dataset
directories are resolved through :mod:`eeg2x.sources`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .paths import V2_ROOT


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    subjects: tuple[str, ...]
    profiles: Mapping[str, str]
    root: str
    convention_subject: str = ""
    task: str = "image_generation"

    def profile_for(self, encoder: str) -> str:
        if encoder not in self.profiles:
            raise KeyError(
                f"dataset {self.name!r} has no profile for encoder {encoder!r}; "
                f"known: {sorted(self.profiles)}")
        return self.profiles[encoder]


def _subs(start: int, end: int) -> tuple[str, ...]:
    return tuple(f"sub-{n:02d}" for n in range(start, end + 1))



THINGSEEG = DatasetSpec(
    name="thingseeg",
    subjects=_subs(1, 10),
    profiles={
        "atm_s": "thingseeg-image-atm-v1",
        "enigma_cnn": "thingseeg-image-atm-v1",
        "labram": "thingseeg-image-labram-atm-v1",
        "reve": "thingseeg-image-reve-atm-v1",
        "luna": "thingseeg-image-luna-atm-v1",
    },
    root="",
    convention_subject="sub-08",
)


NOD = DatasetSpec(
    name="nod",
    subjects=_subs(1, 80),
    profiles={
        "atm_s": "nod-image-atm-v1",
        "enigma_cnn": "nod-image-atm-v1",
        "labram": "nod-image-labram-atm-v1",
        "reve": "nod-image-reve-atm-v1",
        "luna": "nod-image-luna-atm-v1",
    },
    root="",
    convention_subject="sub-01",
)


GROOTSWAGERS = DatasetSpec(
    name="grootswagers",
    subjects=_subs(1, 16),
    profiles={
        "atm_s": "grootswagers-image-atm-v1",
        "enigma_cnn": "grootswagers-image-atm-v1",
        "labram": "grootswagers-image-labram-atm-v1",
        "reve": "grootswagers-image-reve-atm-v1",
        "luna": "grootswagers-image-luna-atm-v1",
    },
    root="",
    convention_subject="sub-01",
)


GROOTSWAGERS2025 = DatasetSpec(
    name="grootswagers2025",
    subjects=tuple(f"sub-{n:03d}" for n in (
        1, 2, 3, 4, 5, 7, 8, 9, *range(11, 29), 30, 31, 32,
        35, 36, 37, 39, 40, *range(42, 47), 48, 49, 51)),
    profiles={
        "atm_s": "grootswagers2025-image-atm-paper-v1",
        "enigma_cnn": "grootswagers2025-image-atm-paper-v1",
        "labram": "grootswagers2025-image-labram-atm-paper-v1",
        "reve": "grootswagers2025-image-reve-atm-paper-v1",
        "luna": "grootswagers2025-image-luna-atm-paper-v1",
    },
    root="",
    convention_subject="sub-001",
)


SEED_DV = DatasetSpec(
    name="seed_dv",
    subjects=_subs(1, 20),
    profiles={
        "eegnet": "seed-dv-video-v1",
        "labram": "seed-dv-video-labram-v1",
        "reve": "seed-dv-video-reve-v1",
        "luna": "seed-dv-video-luna-v1",
        "eegvid_nice": "seed-dv-video-eegvid-nice-v1",
    },
    root="",
    convention_subject="sub-01",
    task="video_generation",
)


SMIT2025 = DatasetSpec(
    name="ds005662",
    subjects=_subs(1, 80),
    profiles={
        "eegnet": "ds005662-video-eegnet-v1",
        "labram": "ds005662-video-labram-v1",
        "reve": "ds005662-video-reve-v1",
        "luna": "ds005662-video-luna-v1",
        "eegvid_nice": "ds005662-video-eegvid-nice-v1",
    },
    root="",
    convention_subject="sub-01",
    task="video_generation",
)


EMD = DatasetSpec(
    name="ds008257",
    subjects=_subs(1, 6),
    profiles={
        "eegnet": "ds008257-video-eegnet-v1",
        "labram": "ds008257-video-labram-v1",
        "reve": "ds008257-video-reve-v1",
        "luna": "ds008257-video-luna-v1",
        "eegvid_nice": "ds008257-video-eegvid-nice-v1",
    },
    root="",
    convention_subject="sub-01",
    task="video_generation",
)


ZUCO2 = DatasetSpec(
    name="zuco2",
    subjects=("YAC", "YAG", "YAK", "YDG", "YDR", "YFR", "YFS", "YHS", "YIS",
              "YLS", "YMD", "YMS", "YRH", "YRK", "YRP", "YSD", "YSL", "YTL"),
    profiles={
        "glim": "zuco2-glim-raw-v1",
        "labram": "zuco2-labram-raw-v1",
        "luna": "zuco2-luna-raw-v1",
        "reve": "zuco2-reve-raw-v1",
    },
    root="",
    convention_subject="YAC",
    task="sentence_generation",
)


CHISCO = DatasetSpec(
    name="chisco",
    subjects=_subs(1, 5),
    profiles={
        "glim": "chisco-glim-raw-v1",
        "labram": "chisco-labram-raw-v1",
        "luna": "chisco-luna-raw-v1",
        "reve": "chisco-reve-raw-v1",
    },
    root="",
    convention_subject="sub-01",
    task="sentence_generation",
)


ZUCO1 = DatasetSpec(
    name="zuco1",
    subjects=("ZAB", "ZDM", "ZDN", "ZGW", "ZJM", "ZJN", "ZJS", "ZKB", "ZKH",
              "ZKW", "ZMG", "ZPH"),
    profiles={
        "glim": "zuco1-glim-raw-v1",
        "labram": "zuco1-labram-raw-v1",
        "luna": "zuco1-luna-raw-v1",
        "reve": "zuco1-reve-raw-v1",
    },
    root="",
    convention_subject="ZAB",
    task="sentence_generation",
)


TMNRED = DatasetSpec(
    name="tmnred",
    subjects=_subs(1, 30),
    profiles={
        "glim": "tmnred-glim-raw-v1",
        "labram": "tmnred-labram-raw-v1",
        "luna": "tmnred-luna-raw-v1",
        "reve": "tmnred-reve-raw-v1",
    },
    root="",
    convention_subject="sub-01",
    task="sentence_generation",
)

DATASETS: dict[str, DatasetSpec] = {
    spec.name: spec
    for spec in (THINGSEEG, NOD, GROOTSWAGERS, GROOTSWAGERS2025,
                 SEED_DV, SMIT2025, EMD, ZUCO1, ZUCO2, CHISCO, TMNRED)
}


def resolve(name: str) -> DatasetSpec:
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; available: {sorted(DATASETS)}")
    return DATASETS[name]


__all__ = ["DATASETS", "DatasetSpec", "resolve"]
