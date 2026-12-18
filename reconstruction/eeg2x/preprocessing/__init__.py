"""Preprocessing layer: one module per dataset and a unified ``preprocess`` entry point.

``GEOMETRY`` maps each ``profile_id`` to the sampling rate, the output sample
count and the LUNA adaptation flag; :func:`preprocess` looks the geometry up,
dispatches to the dataset module and forwards it.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict

from eeg2x.datasets import DatasetSpec

log = logging.getLogger("eeg2x.preprocessing")

GEOMETRY: Dict[str, Dict[str, object]] = {

    "thingseeg-image-atm-v1":          {"output_prefix": "thingseeg_atm", "target_sr": 250.0, "output_samples": 250, "luna": False},
    "thingseeg-image-labram-atm-v1":   {"output_prefix": "thingseeg_atm", "target_sr": 200.0, "output_samples": 200, "luna": False},
    "thingseeg-image-reve-atm-v1":     {"output_prefix": "thingseeg_atm", "target_sr": 200.0, "output_samples": 200, "luna": False},
    "thingseeg-image-luna-atm-v1":     {"output_prefix": "thingseeg_atm", "target_sr": 256.0, "output_samples": 280, "luna": True},

    "grootswagers-image-atm-v1":        {"output_prefix": "grootswagers_atm", "target_sr": 250.0, "output_samples": 276, "luna": False},
    "grootswagers-image-labram-atm-v1": {"output_prefix": "grootswagers_labram_atm", "target_sr": 200.0, "output_samples": 200, "luna": False},
    "grootswagers-image-reve-atm-v1":   {"output_prefix": "grootswagers_reve_atm", "target_sr": 200.0, "output_samples": 200, "luna": False},
    "grootswagers-image-luna-atm-v1":   {"output_prefix": "grootswagers_luna_atm", "target_sr": 256.0, "output_samples": 280, "luna": True},

    "grootswagers2025-image-atm-paper-v1":        {"output_prefix": "grootswagers2025_atm", "target_sr": 250.0, "output_samples": 226, "luna": False},
    "grootswagers2025-image-labram-atm-paper-v1": {"output_prefix": "grootswagers2025_labram_atm", "target_sr": 200.0, "output_samples": 200, "luna": False},
    "grootswagers2025-image-reve-atm-paper-v1":   {"output_prefix": "grootswagers2025_reve_atm", "target_sr": 200.0, "output_samples": 200, "luna": False},
    "grootswagers2025-image-luna-atm-paper-v1":   {"output_prefix": "grootswagers2025_luna_atm", "target_sr": 256.0, "output_samples": 280, "luna": True},

    "nod-image-atm-v1":        {"output_prefix": "nod_atm", "target_sr": 250.0, "output_samples": 226, "luna": False},
    "nod-image-labram-atm-v1": {"output_prefix": "nod_labram_atm", "target_sr": 200.0, "output_samples": 200, "luna": False},
    "nod-image-reve-atm-v1":   {"output_prefix": "nod_reve_atm", "target_sr": 200.0, "output_samples": 200, "luna": False},
    "nod-image-luna-atm-v1":   {"output_prefix": "nod_luna_atm", "target_sr": 256.0, "output_samples": 280, "luna": True},
}


def geometry_for(profile_id: str) -> Dict[str, object]:
    if profile_id not in GEOMETRY:
        raise KeyError(
            f"no preprocessing geometry for profile {profile_id!r}; "
            f"known: {sorted(GEOMETRY)}")
    return dict(GEOMETRY[profile_id])


def _thingseeg(subject, out_dir, profile_id, data_root, *, overwrite, **geom) -> int:
    """Dispatch to ThingsEEG, forwarding the profile's sampling rate.

    Epoch cropping and LUNA adaptation happen inside the ThingsEEG module, which
    branches on ``profile_id`` and derives its own geometry.
    """
    from .thingseeg import preprocess_subject

    return preprocess_subject(subject, out_dir, things_root=None,
                              profile_id=profile_id,
                              target_sr=geom["target_sr"],
                              overwrite=overwrite)


def _grootswagers(subject, out_dir, profile_id, data_root, *, overwrite, **geom) -> int:

    from .grootswagers import process_grootswagers
    return process_grootswagers(subject, data_root, out_dir,
                                profile_id=profile_id,
                                target_sr=geom["target_sr"],
                                output_samples=geom["output_samples"],
                                luna=geom["luna"],
                                output_prefix=geom["output_prefix"],
                                layout="per_session")


def _grootswagers2025(subject, out_dir, profile_id, data_root, *, overwrite, **geom) -> int:
    from .grootswagers2025 import process_subject
    return process_subject(subject, data_root, out_dir,
                           profile_id=profile_id,
                           target_sr=geom["target_sr"],
                           output_samples=geom["output_samples"],
                           luna=geom["luna"],
                           output_prefix=geom["output_prefix"],
                           layout="per_session")


def _nod(subject, out_dir, profile_id, data_root, *, overwrite, **geom) -> int:
    from .nod import process_nod_atm
    return process_nod_atm(subject, data_root, out_dir,
                           profile_id=profile_id,
                           target_sr=geom["target_sr"],
                           output_samples=geom["output_samples"],
                           luna=geom["luna"],
                           output_prefix=geom["output_prefix"])


_ADAPTERS: Dict[str, Callable[..., int]] = {
    "thingseeg": _thingseeg,
    "nod": _nod,
    "grootswagers": _grootswagers,
    "grootswagers2025": _grootswagers2025,
}


def _seed_dv(subject, out_dir, encoder, data_root, *, overwrite):
    from .seed_dv import build_branch, process_subject
    number = int(str(subject).split("-")[-1])
    return process_subject(Path(data_root), Path(out_dir), number,
                           branches=[build_branch(encoder)])


def _ds005662(subject, out_dir, encoder, data_root, *, overwrite):
    from .ds005662 import ds005662_build_branch, ds005662_process_subject
    return ds005662_process_subject(Path(data_root), Path(out_dir), subject,
                                    branches=[ds005662_build_branch(encoder)])


def _ds008257(subject, out_dir, encoder, data_root, *, overwrite):
    from .ds008257 import (
        ds008257_build_branch, ds008257_process_subject,
        load_ds008257_captions, load_ds008257_stimuli,
    )
    return ds008257_process_subject(
        Path(data_root), load_ds008257_stimuli(), load_ds008257_captions(),
        Path(out_dir), subject, [ds008257_build_branch(encoder)])


_VIDEO_ADAPTERS: Dict[str, Callable[..., object]] = {
    "seed_dv": _seed_dv,
    "ds005662": _ds005662,
    "ds008257": _ds008257,
}


def _zuco2(subject, out_dir, encoder, data_root, *, overwrite):
    from eeg2x.paths import V2_TEXT_ROOT
    from .zuco2 import prepare
    source = (Path(data_root) if data_root is not None else
              V2_TEXT_ROOT / "seed2000_source" / "zuco2_eeg_label_8variants.df")
    if not Path(source).is_file():
        raise FileNotFoundError(f"missing ZuCo2 source dataframe {source}")
    return prepare(str(source), str(out_dir), subjects=[subject],
                   encoders=[encoder])


def _chisco(subject, out_dir, encoder, data_root, *, overwrite):
    from eeg2x.paths import V2_TEXT_ROOT
    from .chisco import prepare
    source = (Path(data_root) if data_root is not None else
              V2_TEXT_ROOT / "seed2000_source" / "chisco_eeg_500hz_imagine.df")
    variants = V2_TEXT_ROOT.parent / "chisco_variants" / "chisco_label_8variants.df"
    if not Path(source).is_file():
        raise FileNotFoundError(f"missing Chisco source dataframe {source}")
    return prepare(str(source), str(out_dir), [encoder],
                   str(variants) if variants.is_file() else None,
                   subjects=[subject])


def _zuco1(subject, out_dir, encoder, data_root, *, overwrite):
    from eeg2x.paths import V2_TEXT_ROOT
    from .zuco1 import prepare
    source = (Path(data_root) if data_root is not None else
              V2_TEXT_ROOT.parent / "EEG2X-Benchmark-v2" / "seed2000_source"
              / "zuco1_eeg_label_8variants.df")
    if not Path(source).is_file():
        raise FileNotFoundError(f"missing ZuCo1 source dataframe {source}")
    return prepare(str(source), str(out_dir), subjects=[subject],
                   encoders=[encoder])


def _tmnred(subject, out_dir, encoder, data_root, *, overwrite):
    from eeg2x.paths import V2_TEXT_ROOT
    from .tmnred import prepare
    source = (Path(data_root) if data_root is not None else
              V2_TEXT_ROOT / "seed2000_source" / "tmnred_eeg_200hz.df")
    variants = V2_TEXT_ROOT.parent / "tmnred_variants" / "tmnred_label_8variants.df"
    if not Path(source).is_file():
        raise FileNotFoundError(f"missing TMNRED source dataframe {source}")
    return prepare(str(source), str(out_dir), [encoder],
                   str(variants) if variants.is_file() else None,
                   subjects=[subject], keep_full_split=True)


_TEXT_ADAPTERS: Dict[str, Callable[..., object]] = {
    "zuco1": _zuco1,
    "zuco2": _zuco2,
    "chisco": _chisco,
    "tmnred": _tmnred,
}


def preprocess(dataset: DatasetSpec, encoder: str, subject: str, *,
               out_dir: str | Path, data_root: str | Path | None = None,
               overwrite: bool = False, **extra) -> object:
    """Preprocess one (dataset, encoder, subject) into HDF5.

    The geometry comes from the profile (see :data:`GEOMETRY`); ``extra`` is
    forwarded to the dataset module for switches specific to one dataset (such
    as ds004018's ``speeds``). Video datasets dispatch through
    ``_VIDEO_ADAPTERS``.
    """
    from eeg2x import sources

    root = Path(data_root) if data_root is not None else sources.dataset_root(dataset.name)
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    profile_id = dataset.profile_for(encoder)

    if dataset.name in _VIDEO_ADAPTERS:
        log.info("%s/%s/%s: profile=%s (video branch)", dataset.name, encoder,
                 subject, profile_id)
        return _VIDEO_ADAPTERS[dataset.name](
            subject, target, encoder, root, overwrite=overwrite)

    if dataset.name in _TEXT_ADAPTERS:
        log.info("%s/%s/%s: profile=%s (text branch)", dataset.name, encoder,
                 subject, profile_id)
        return _TEXT_ADAPTERS[dataset.name](
            subject, target, encoder, data_root, overwrite=overwrite)

    if dataset.name not in _ADAPTERS:
        raise KeyError(
            f"no preprocessing adapter for {dataset.name!r}; "
            f"known: {sorted(_ADAPTERS)} + video {sorted(_VIDEO_ADAPTERS)}")
    geometry = geometry_for(profile_id)
    log.info("%s/%s/%s: profile=%s sr=%s samples=%s luna=%s",
             dataset.name, encoder, subject, profile_id,
             geometry["target_sr"], geometry["output_samples"], geometry["luna"])
    return _ADAPTERS[dataset.name](
        subject, target, profile_id, root, overwrite=overwrite, **geometry, **extra)


__all__ = ["GEOMETRY", "geometry_for", "preprocess"]
