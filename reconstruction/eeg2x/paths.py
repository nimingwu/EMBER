"""Path resolution for benchmark inputs and artifacts.

A location combines (dataset, model, subject, encoder) with a ``layout``
selector: the unified tree is ``artifacts/<dataset>/<model>/<subject>`` and the
per-experiment tree packs the dataset, encoder and subject tag into directory names.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from eeg2x import sources


V3_ROOT = Path(__file__).resolve().parents[1]


V2_ROOT = Path(os.environ.get(
    "EEG2X_V2_ROOT",
    V3_ROOT.parent / "EEG2X-Benchmark-v2-test",
)).resolve()



V2_VIDEO_ROOT = Path(os.environ.get(
    "EEG2X_V2_VIDEO_ROOT",
    V3_ROOT.parents[1] / "EEG2X-Benchmark-v2-video",
)).resolve()



V2_TEXT_ROOT = Path(os.environ.get(
    "EEG2X_V2_TEXT_ROOT",
    V3_ROOT.parents[1] / "EEG2X-Benchmark-v2-text",
)).resolve()


V2_FRAMEWORK_EXPERIMENT = str(sources.v2("framework_experiment"))


_SEED = str(sources.v2("seed_suffix"))


def video_artifact_dir(dataset: str, encoder: str, subject: str) -> Path:
    """Directory of one encoder and subject in the video framework tree."""
    track = sources.video_track(dataset)
    return V2_VIDEO_ROOT / "runs" / track.eeg2video_run / encoder / subject


def video_h5_dir(dataset: str, encoder: str, *,
                 layout: Layout = "v2") -> Path:
    """HDF5 directory for one encoder branch of the video framework, all subjects.

    The per-experiment layout is ``h5_<dataset>/<encoder>/`` and the unified layout is
    ``h5/<dataset>/<encoder>/``. Files are named by subject rather than by
    subdirectory.
    """
    if layout == "v3":
        return V3_ROOT / "h5" / dataset / encoder
    if layout != "v2":
        raise ValueError(f"layout must be 'v2' or 'v3', got {layout!r}")
    return V2_VIDEO_ROOT / sources.video_track(dataset).h5 / encoder


def video_dataset_id(dataset: str) -> str:
    """HDF5 file-name prefix and event_concept namespace."""
    return sources.video_track(dataset).dataset_id

Layout = Literal["v2", "v3"]


_V2_THINGSEEG_SLUG = {
    str(key): str(value)
    for key, value in sources.v2("thingseeg_slugs").items()
}


_V2_FLAT_SLUG = {
    str(key): str(value)
    for key, value in sources.v2("flat_slugs").items()
}


def subject_tag(subject: str) -> str:
    """``sub-01`` -> ``sub01`` for flat naming."""
    return str(subject).replace("-", "")


def _check_layout(layout: str) -> Layout:
    if layout not in ("v2", "v3"):
        raise ValueError(f"layout must be 'v2' or 'v3', got {layout!r}")
    return layout


def h5_dir(dataset: str, encoder: str, subject: str, *,
           layout: Layout | None = None) -> Path:
    """HDF5 directory for one (dataset, encoder, subject).

    ``grootswagers2025`` defaults to the unified layout, all other datasets to the
    per-experiment layout.
    """
    if layout is None:
        layout = "v3" if dataset == "grootswagers2025" else "v2"
    _check_layout(layout)
    if layout == "v3":
        return V3_ROOT / "h5" / dataset / encoder / subject

    tag = subject_tag(subject)
    if dataset == "thingseeg":

        slug = _V2_THINGSEEG_SLUG.get(encoder, encoder)
        return V2_ROOT / "h5" / V2_FRAMEWORK_EXPERIMENT / slug / subject
    slug = _V2_FLAT_SLUG.get(encoder, encoder)
    if dataset == "nod":
        if encoder == "atm_s":

            base = V2_ROOT / "h5" / f"nod_{tag}_atm_linear_{_SEED}"
        else:
            base = V2_ROOT / "h5" / f"nod_{slug}_{tag}_{_SEED}"


        return base / subject
    return V2_ROOT / "h5" / f"{dataset}_{slug}_{tag}_{_SEED}"


def artifact_dir(dataset: str, model: str, subject: str, *,
                 encoder: str | None = None, layout: Layout = "v2") -> Path:
    """Artifact directory for one (dataset, model[, encoder], subject).

    ``model`` is ``only_clip`` / ``atm_full`` / ``avde`` / ``enigma`` / ``dummy``.
    Frameworks take an ``encoder``; baselines reject one because their encoder is
    fixed.
    """
    _check_layout(layout)
    if layout == "v3":
        base = V3_ROOT / "artifacts" / dataset / model / subject
        return base / encoder if encoder else base

    tag = subject_tag(subject)
    if model == "only_clip":
        if not encoder:
            raise ValueError("model 'only_clip' needs an encoder")
        if dataset == "thingseeg":
            slug = _V2_THINGSEEG_SLUG.get(encoder, encoder)
            return V2_ROOT / "artifacts" / V2_FRAMEWORK_EXPERIMENT / slug / subject
        slug = _V2_FLAT_SLUG.get(encoder, encoder)
        if dataset == "nod" and encoder == "atm_s":

            return V2_ROOT / "artifacts" / f"nod_{tag}_atm_linear_{_SEED}"
        return V2_ROOT / "artifacts" / f"{dataset}_{slug}_{tag}_{_SEED}"
    if encoder is not None:
        raise ValueError(
            f"baseline {model!r} must not carry an encoder (its encoder is fixed); "
            f"got {encoder!r}")
    if model == "atm_full":

        if dataset == "nod":
            return V2_ROOT / "artifacts" / f"nod_{tag}_atm_full_{_SEED}"
        return V2_ROOT / "artifacts" / f"{dataset}_atm_full_{tag}_{_SEED}"
    return V2_ROOT / "artifacts" / f"{model}_{dataset}_{tag}_{_SEED}"


def require_v3_output(path: Path) -> Path:
    """Return ``path`` resolved, requiring it to lie inside the repository root.

    This guard covers write targets; read paths come from :func:`artifact_dir` and
    :func:`h5_dir`.
    """
    resolved = Path(path).resolve()
    if V3_ROOT not in resolved.parents and resolved != V3_ROOT:
        raise ValueError(
            f"benchmark outputs must live under {V3_ROOT}, got {resolved}")
    return resolved


__all__ = [
    "Layout",
    "V2_ROOT",
    "V2_VIDEO_ROOT",
    "V3_ROOT",
    "artifact_dir",
    "h5_dir",
    "require_v3_output",
    "subject_tag",
    "video_artifact_dir",
    "video_dataset_id",
    "video_h5_dir",
]
