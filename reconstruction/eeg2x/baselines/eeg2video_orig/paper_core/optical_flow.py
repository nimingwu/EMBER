"""Fast/Slow labels for the Dynamic GLMNet, computed from optical flow.

The score of a clip is the mean optical-flow magnitude between consecutive
frames, and the Fast/Slow split is taken at the median of the stimulus set.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

LOG = logging.getLogger("eeg2video_paper.optical_flow")




MAX_FRAMES = 64


def _read_gray(path: Path) -> List[np.ndarray]:
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open stimulus video {path}")
    frames: List[np.ndarray] = []
    while len(frames) < MAX_FRAMES:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    capture.release()
    if len(frames) < 2:
        raise RuntimeError(f"{path} yielded {len(frames)} frames; need >= 2")
    return frames


def optical_flow_score(path: Path) -> float:
    """Mean optical-flow magnitude over one clip, in pixels per frame.

    Flow is estimated between every consecutive frame pair and the magnitudes are
    averaged over all pairs and pixels.
    """

    import cv2

    frames = _read_gray(Path(path))
    magnitudes = []
    for previous, current in zip(frames[:-1], frames[1:]):
        flow = cv2.calcOpticalFlowFarneback(
            previous, current, None,
            pyr_scale=0.5, levels=3, winsize=15, iterations=3,
            poly_n=5, poly_sigma=1.2, flags=0,
        )
        magnitudes.append(np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2).mean())
    return float(np.mean(magnitudes))


def fast_slow_labels(
    stimuli: Sequence[Path],
    threshold: Optional[float] = None,
) -> Tuple[Dict[str, float], Dict[str, int], float]:
    """Compute optical-flow scores and Fast/Slow labels for a stimulus set.

    ``threshold`` defaults to the median score of the set, which balances the two
    classes.
    """

    scores: Dict[str, float] = {}
    for path in sorted(stimuli):
        scores[path.name] = optical_flow_score(path)
    values = np.asarray(list(scores.values()), dtype=np.float64)
    if threshold is None:
        threshold = float(np.median(values))
        LOG.info("OFS median threshold for this stimulus set: %.4f "
                 "(SEED-DV's published value is 1.799)", threshold)
    labels = {name: int(score >= threshold) for name, score in scores.items()}
    fast = sum(labels.values())
    LOG.info("Fast/Slow split: %d fast / %d slow (threshold %.4f)",
             fast, len(labels) - fast, threshold)
    return scores, labels, float(threshold)
