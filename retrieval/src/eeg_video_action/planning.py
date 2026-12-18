"""Validate the released files and define shared, non-overlapping video windows."""

from __future__ import annotations

import math
import re
from pathlib import Path


VIDEO_NAME = re.compile(r"^(\d{2})_.+\.mp4$", re.IGNORECASE)
BAD_CHANNEL = re.compile(r"\b[AB](?:[1-9]|[12]\d|3[0-2])\b")
ACQUISITION_NAMES = [f"A{i}" for i in range(1, 33)] + [f"B{i}" for i in range(1, 33)]
EOG_NAMES = [f"EXG{i}" for i in range(1, 5)]


def discover(root: Path, expected_subjects: int, expected_video_ids: list[str]):
    eeg_root = root / "SingleShot" / "SingleShot"
    video_root = root / "video" / "video"
    subjects = sorted(p for p in eeg_root.glob("SUB_*") if p.is_dir())
    if len(subjects) != expected_subjects:
        raise ValueError(f"Expected {expected_subjects} subjects; found {len(subjects)}")
    videos = {}
    for path in sorted(video_root.glob("*.mp4")):
        match = VIDEO_NAME.fullmatch(path.name)
        if not match or match.group(1) in videos:
            raise ValueError(f"Unexpected or duplicate video filename: {path}")
        videos[match.group(1)] = path
    if set(videos) != set(expected_video_ids):
        raise ValueError(f"Video IDs differ: found {sorted(videos)}")
    for subject in subjects:
        set_files = list(subject.glob("*_eeg.set"))
        sets = {p.name[:2]: p for p in set_files}
        if len(set_files) != len(videos) or set(sets) != set(videos):
            raise ValueError(f"{subject.name}: expected all 13 .set files")
        for uid, path in sets.items():
            if path.name != f"{uid}_eeg.set" or not path.with_suffix(".fdt").is_file():
                raise ValueError(f"Incomplete EEGLAB pair: {path}")
        if not (subject / "README.txt").is_file():
            raise FileNotFoundError(subject / "README.txt")
    return subjects, videos


def bad_channels(note: str) -> list[str]:
    names = BAD_CHANNEL.findall(note.upper())
    return sorted(set(names), key=lambda x: (x[0], int(x[1:])))


def count_windows(durations: list[float], trim_seconds: float, window_seconds: float) -> int:
    if not durations or not all(math.isfinite(d) and d > 0 for d in durations):
        raise ValueError("Missing or invalid video/EEG duration")
    available = min(durations) - 2 * trim_seconds
    count = math.floor((available + 1e-9) / window_seconds)
    if count < 2:
        raise ValueError(f"Too few windows after paper edge trimming: {count}")
    return count


def target_id(video_id: str, index: int) -> str:
    return f"{video_id}/window-{index:04d}"
