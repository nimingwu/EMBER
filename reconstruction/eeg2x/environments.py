"""Environment registry: the packages each framework or baseline requires, checked
against the current interpreter.

For each framework and encoder it reports the satisfiable environment, the missing
packages, and the notes file describing that environment. The checks use
``importlib.util.find_spec`` and ``importlib.metadata.version``.
"""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from importlib import metadata
from typing import Dict, Iterable, List, Mapping, Tuple


@dataclass(frozen=True)
class EnvironmentSpec:
    name: str
    description: str
    requirements: Tuple[str, ...]
    file: str
    notes: str = ""


ENVIRONMENTS: Dict[str, EnvironmentSpec] = {
    "image": EnvironmentSpec(
        "image", "Only-CLIP image framework (atm_s / reve / enigma_cnn) and ENIGMA",
        ("torch", "diffusers", "transformers", "timm", "mne", "h5py",
         "sklearn", "numpy", "PIL", "einops"),
        "environments/image.txt",
        notes="local environment; includes braindecode and rotary, shared by all five encoders"),
    "image-braindecode": EnvironmentSpec(
        "image-braindecode", "image environment plus LaBraM (braindecode==1.3.2)",
        ("torch", "diffusers", "transformers", "timm", "mne", "h5py",
         "sklearn", "numpy", "PIL", "einops", "braindecode"),
        "environments/image-braindecode.txt",
        notes="local environment"),
    "image-luna": EnvironmentSpec(
        "image-luna", "image environment plus LUNA (rotary-embedding-torch==0.8.9)",
        ("torch", "diffusers", "transformers", "timm", "mne", "h5py",
         "sklearn", "numpy", "PIL", "einops", "rotary_embedding_torch"),
        "environments/image-luna.txt",
        notes="local environment"),
    "video": EnvironmentSpec(
        "video", "EEG-to-Video framework and EEGVid / EEG2Video Orig",
        ("torch", "diffusers", "transformers", "torch_geometric",
         "rotary_embedding_torch", "mne", "h5py", "sklearn", "cv2",
         "pandas", "einops", "PIL"),
        "environments/video.txt",
        notes="local environment"),
    "text": EnvironmentSpec(
        "text", "GLIM text framework and GLIM Orig",
        ("torch", "lightning", "transformers", "timm", "sentence_transformers",
         "torchmetrics", "nltk", "rouge_score", "bert_score", "h5py", "mne",
         "pandas"),
        "environments/text.txt",
        notes="local environment"),
}


def _candidate_names(model: str, encoder: str | None) -> Tuple[str, ...]:
    if model == "only_clip":
        if encoder == "labram":
            return ("image-braindecode",)
        if encoder == "luna":
            return ("image-luna",)
        return ("image",)
    if model in ("eeg2video", "eeg2video_orig", "eegvid_orig"):
        return ("video",)
    if model in ("glim", "glim_orig", "eeg2text_orig", "rag_orig"):
        return ("text",)
    if model in ("enigma", "avde"):
        return ("image",)
    return ()


def missing_packages(spec: EnvironmentSpec) -> List[str]:
    return [name for name in spec.requirements
            if importlib.util.find_spec(name) is None]


def package_version(name: str) -> str | None:
    try:
        return metadata.version(name.replace("_", "-"))
    except metadata.PackageNotFoundError:
        return None


def candidates(model: str, encoder: str | None = None) -> List[EnvironmentSpec]:
    return [ENVIRONMENTS[name] for name in _candidate_names(model, encoder)]


def require_environment(model: str, encoder: str | None = None) -> EnvironmentSpec | None:
    """Return the first environment whose required packages are all importable.

    Raises ``RuntimeError`` listing the missing packages and notes file of every
    candidate when none is satisfied. Returns ``None`` for an unknown model.
    """
    options = candidates(model, encoder)
    if not options:
        return None
    reports = []
    for spec in options:
        missing = missing_packages(spec)
        if not missing:
            return spec
        reports.append(f"{spec.name}: missing {missing} (see {spec.file})")
    raise RuntimeError(
        f"{model}"
        + (f"/{encoder}" if encoder else "")
        + " cannot run in this interpreter. "
        + " | ".join(reports)
        + f". Current interpreter: {sys.executable}")


def report() -> Dict[str, object]:
    """Machine-readable output of ``benchmark.py env``."""
    names = sorted({name for spec in ENVIRONMENTS.values()
                    for name in spec.requirements})
    packages = {name: package_version(name) for name in names}
    envs = {}
    for key, spec in ENVIRONMENTS.items():
        missing = missing_packages(spec)
        envs[key] = {
            "description": spec.description,
            "file": spec.file,
            "missing": missing,
            "ok": not missing,
            "notes": spec.notes,
        }
    runnable = {}
    for model, encoder in (
            ("only_clip", None), ("only_clip", "labram"), ("only_clip", "luna"),
            ("eeg2video", None), ("glim", None), ("enigma", None),
            ("avde", None), ("eeg2video_orig", None), ("eegvid_orig", None),
            ("glim_orig", None), ("eeg2text_orig", None), ("rag_orig", None)):
        key = model if encoder is None else f"{model}:{encoder}"
        options = candidates(model, encoder)
        runnable[key] = {
            "environments": [spec.name for spec in options],
            "ok": any(not missing_packages(spec) for spec in options),
            "missing": [missing_packages(spec) for spec in options],
        }
    return {
        "executable": sys.executable,
        "python": sys.version.split()[0],
        "packages": packages,
        "environments": envs,
        "runnable": runnable,
    }


__all__ = [
    "ENVIRONMENTS", "EnvironmentSpec", "candidates", "missing_packages",
    "package_version", "report", "require_environment",
]
