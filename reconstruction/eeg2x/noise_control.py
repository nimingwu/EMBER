"""Noise control for reconstruction: freeze the weights and replace the entire EEG with
N(0,1) sampled on CPU.

Text, labels, prompt and image targets stay untouched, and the EEG replacement keeps
shape, dtype and device, so inference and evaluation run as in the clean condition.
Artifacts land in the ``noise_control`` namespace, condition metadata in a
``*.meta.json`` sidecar, and the noise seed is recorded alongside them. A single
``torch.Generator`` drives the whole process, so the same seed, batch size and data
order reproduce the same noise on any device.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch


NOISE_CHOICES = ("none", "gaussian")


NOISE_SUBDIR = "noise_control"


def add_noise_arguments(parser: argparse.ArgumentParser, *, seed: int) -> None:
    """Add ``--noise`` / ``--noise-seed`` to a reconstruction inference entry point
    (off by default)."""
    parser.add_argument(
        "--noise", choices=NOISE_CHOICES, default="none",
        help="noise control. 'gaussian' replaces the whole EEG with N(0,1) "
             "(shape/dtype/device unchanged); all weights are frozen, artifacts go "
             "under noise_control/, and clean results are never overwritten")
    parser.add_argument(
        "--noise-seed", type=int, default=seed,
        help="noise sampling seed; defaults to the benchmark global seed so this noise "
             "is reproducible and recorded with the artifacts")


def noise_enabled(noise: str) -> bool:
    if noise not in NOISE_CHOICES:
        raise ValueError(f"Unknown noise condition {noise!r}; expected one of {NOISE_CHOICES}")
    return noise != "none"


def noise_generator(seed: int) -> torch.Generator:
    """Return a seeded CPU ``torch.Generator`` for noise sampling."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    return generator


def inject_noise(tensor: torch.Tensor, generator: Optional[torch.Generator],
                 *, valid_samples: Optional[int] = None) -> torch.Tensor:
    """Replace the EEG with N(0,1) while preserving shape, dtype and device.

    A ``generator`` of ``None`` returns ``tensor`` unchanged, so callers can invoke this
    unconditionally. Each call consumes generator state, so the noise is a function of
    seed, batch size and data order.

    ``valid_samples`` bounds the noised prefix for encoders whose input carries
    structural zero padding after the signal; the tail is kept at zero. ``None`` noises
    the whole segment.
    """
    if generator is None:
        return tensor
    noise = torch.randn(tuple(tensor.shape), generator=generator,
                        dtype=torch.float32, device="cpu")
    if valid_samples is not None and valid_samples < tensor.shape[-1]:

        noise[..., valid_samples:] = 0.0
    return noise.to(device=tensor.device, dtype=tensor.dtype)


def resolve_noise_dir(root: str | Path, noise: str) -> Path:
    """Artifact directory for a noise condition; returns the clean directory unchanged
    for ``none``."""
    root = Path(root)
    return root / NOISE_SUBDIR if noise_enabled(noise) else root


def resolve_noise_path(path: str | Path, noise: str) -> Path:
    """File name for a noise condition, suffixed at most once."""
    path = Path(path)
    if noise_enabled(noise) and "noise" not in path.stem:
        path = path.with_name(f"{path.stem}_noise{path.suffix}")
    return path


def noise_meta(noise: str, noise_seed: int, **extra: Any) -> Dict[str, Any]:
    """Condition provenance record for the sidecar meta file."""
    return {
        "noise": noise,
        "noise_seed": int(noise_seed),
        "weights": "frozen (eval() + no_grad())",
        "eeg": ("replaced by N(0,1) at float32 on CPU then moved to the target "
                "device" if noise_enabled(noise) else "untouched"),
        "task_scope": "image_generation only; retrieval paths are not instrumented",
        **extra,
    }


def write_noise_meta(path: str | Path, payload: Dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    return path


def validate_noise_outputs(clean: str | Path, noisy: str | Path) -> None:
    """Compare clean and noise image directories row by row.

    Raises ``AssertionError`` when any image is byte-identical across the two
    conditions, which shows the injection had no effect.
    """
    clean_dir, noisy_dir = Path(clean), Path(noisy)
    if not clean_dir.is_dir() or not noisy_dir.is_dir():
        raise FileNotFoundError(
            f"Need both clean and noise image dirs to compare: {clean_dir}, {noisy_dir}")
    clean_names = sorted(path.name for path in clean_dir.glob("sample-*.png"))
    noisy_names = sorted(path.name for path in noisy_dir.glob("sample-*.png"))
    if not clean_names or clean_names != noisy_names:
        raise ValueError(
            f"Clean/noise image sets differ: {len(clean_names)} vs "
            f"{len(noisy_names)} file(s)")
    identical = [name for name in clean_names
                 if (clean_dir / name).read_bytes() == (noisy_dir / name).read_bytes()]
    if identical:
        raise AssertionError(
            f"{len(identical)}/{len(clean_names)} image(s) are byte-identical "
            f"between the clean and noise conditions (e.g. {identical[0]}); the "
            "noise injection did not take effect")
