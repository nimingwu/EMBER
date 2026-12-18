"""Small utilities and the resource directory shared by the video datasets.

``_resize_rgb`` is shared by the video loaders; ``RESOURCES`` points at the
stimulus-annotation JSON shipped with the package.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

RESOURCES = Path(__file__).resolve().parent / "resources"
FRAME_WIDTH = 512
FRAME_HEIGHT = 288


def _resize_rgb(frame: np.ndarray) -> np.ndarray:
    """Convert a BGR source frame to RGB and resize it to the video geometry."""

    import cv2

    return cv2.resize(
        frame[..., ::-1], (FRAME_WIDTH, FRAME_HEIGHT),
        interpolation=cv2.INTER_LINEAR,
    )
