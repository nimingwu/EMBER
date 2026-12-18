"""Artifact registry backed by the JSON manifest bundled with the package.

Run directories, HDF5 directories, feature stores and pretrained checkpoint names are
declared in ``manifests/sources.json`` and resolved through this module.

Running ``python -m eeg2x.sources`` prints every unresolved entry.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

MANIFEST_PATH = Path(__file__).resolve().parent / "manifests" / "sources.json"


@lru_cache(maxsize=1)
def manifest() -> dict[str, Any]:
    with MANIFEST_PATH.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{MANIFEST_PATH}: top level must be an object")
    return data


def _section(*keys: str) -> Any:
    node: Any = manifest()
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            raise KeyError(
                f"{MANIFEST_PATH}: missing section {'.'.join(keys)!r}")
        node = node[key]
    return node


def _pick(mapping: dict[str, Any], key: str, what: str) -> Any:
    if key not in mapping:
        raise KeyError(f"no {what} {key!r}; known: {sorted(mapping)}")
    return mapping[key]


def _path(value: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(value)))


def dataset_subdir(name: str) -> str:
    """Directory name of one dataset below the data root."""
    return str(_pick(_section("datasets"), name, "dataset directory"))


def dataset_root(name: str) -> Path:
    """Absolute dataset directory, built from the configured data root."""
    from . import roots

    return roots.data_root() / dataset_subdir(name)


def checkpoint_path(section: str, key: str) -> Path:
    """Resolve one checkpoint entry against its named root."""
    from . import roots

    row = _pick(_section("checkpoints", section), key, f"{section} checkpoint")
    if isinstance(row, str):
        return _path(row)
    return roots.root(str(row["root"])) / str(row["path"])






def v2(key: str) -> Any:
    return _pick(_section("v2"), key, "v2 constant")






@dataclass(frozen=True)
class TextRun:
    dataset: str
    variant: str
    run: str
    h5: str


@dataclass(frozen=True)
class TextTrack:
    dataset: str
    run: str
    h5: str
    words: str | None = None


def _text_rows(kind: str) -> list[dict[str, Any]]:
    rows = _section("text", kind)
    if not isinstance(rows, list):
        raise ValueError(f"{MANIFEST_PATH}: text.{kind} must be a list")
    return rows


@lru_cache(maxsize=1)
def _glim_index() -> dict[tuple[str, str], TextRun]:
    index: dict[tuple[str, str], TextRun] = {}
    for row in _text_rows("glim"):
        key = (str(row["dataset"]), str(row["variant"]))
        if key in index:
            raise ValueError(f"{MANIFEST_PATH}: duplicate GLIM entry {key}")
        index[key] = TextRun(key[0], key[1], str(row["run"]), str(row["h5"]))
    return index


def text_run(dataset: str, variant: str) -> TextRun:
    key = (dataset, variant)
    index = _glim_index()
    if key not in index:
        known = sorted(f"{d}/{v}" for d, v in index)
        raise KeyError(f"no GLIM text run for {key}; known: {known}")
    return index[key]


def text_keys() -> list[str]:
    return sorted(f"{row.dataset}/{row.variant}" for row in _glim_index().values())


@lru_cache(maxsize=1)
def _eeg2text_index() -> dict[str, TextTrack]:
    return {
        str(row["dataset"]): TextTrack(
            str(row["dataset"]), str(row["run"]), str(row["h5"]),
            str(row["words"]) if row.get("words") else None)
        for row in _text_rows("eeg2text")
    }


def eeg2text_run(dataset: str) -> TextTrack:
    return _pick(_eeg2text_index(), dataset, "EEG-To-Text track")


def eeg2text_datasets() -> list[str]:
    return sorted(_eeg2text_index())


@lru_cache(maxsize=1)
def _rag_index() -> dict[str, TextTrack]:
    return {
        str(row["dataset"]): TextTrack(
            str(row["dataset"]), str(row["run"]), str(row["h5"]))
        for row in _text_rows("rag")
    }


def rag_run(dataset: str) -> TextTrack:
    return _pick(_rag_index(), dataset, "RAG track")


def rag_datasets() -> list[str]:
    return sorted(_rag_index())


def text_pretrained(variant: str) -> str:
    return str(_pick(_section("text", "pretrained"), variant,
                     "text pretrained checkpoint"))


def text_labram_default() -> str:
    return str(_section("text", "labram_default"))






@dataclass(frozen=True)
class VideoTrack:
    dataset: str
    eeg2video_run: str
    eeg2video_orig_runs: tuple[str, ...]
    eegvid_run: str
    h5: str
    dataset_id: str
    subjects: tuple[str, ...]


@lru_cache(maxsize=1)
def _video_index() -> dict[str, VideoTrack]:
    tracks: dict[str, VideoTrack] = {}
    for dataset, row in _section("video", "tracks").items():
        tracks[dataset] = VideoTrack(
            dataset=dataset,
            eeg2video_run=str(row["eeg2video_run"]),
            eeg2video_orig_runs=tuple(str(x) for x in row["eeg2video_orig_runs"]),
            eegvid_run=str(row["eegvid_run"]),
            h5=str(row["h5"]),
            dataset_id=str(row["dataset_id"]),
            subjects=tuple(str(x) for x in row["subjects"]),
        )
    return tracks


def video_track(dataset: str) -> VideoTrack:
    return _pick(_video_index(), dataset, "video dataset")


def video_datasets() -> list[str]:
    return sorted(_video_index())


def video_default_run_name() -> str:
    return str(_section("video", "default_run_name"))






def avde_weight(key: str) -> str:
    return str(_pick(_section("checkpoints", "avde", "weights"), key,
                     "AVDE weight"))


def avde_checkpoint(key: str) -> str:
    row = _pick(_section("checkpoints", "avde", "outputs"), key,
                "AVDE checkpoint")
    return f"{row['stage']}/{row['file']}"


def avde_filename(key: str) -> str:
    row = _pick(_section("checkpoints", "avde", "outputs"), key,
                "AVDE checkpoint")
    return str(row["file"])


def video_checkpoint(key: str) -> Path:
    return checkpoint_path("video", key)


def metric_checkpoint(key: str) -> Path:
    return checkpoint_path("metrics", key)


def encoder_checkpoint(key: str) -> dict[str, str]:
    row = _pick(_section("checkpoints", "encoders"), key, "encoder checkpoint")
    return {str(k): str(v) for k, v in row.items()}


def baseline_checkpoint(baseline: str, key: str) -> str:
    return str(_pick(_section("checkpoints", baseline), key,
                     f"{baseline} checkpoint"))






def _expected_paths() -> list[tuple[str, Path]]:
    from eeg2x.paths import V2_ROOT, V2_TEXT_ROOT, V2_VIDEO_ROOT

    expected: list[tuple[str, Path]] = []
    for row in _glim_index().values():
        expected.append((f"glim/{row.dataset}/{row.variant}/run",
                         V2_TEXT_ROOT / "outputs" / row.run))
        expected.append((f"glim/{row.dataset}/{row.variant}/h5",
                         V2_TEXT_ROOT / row.h5))
    for row in _eeg2text_index().values():
        expected.append((f"eeg2text/{row.dataset}/run",
                         V2_TEXT_ROOT / "outputs" / row.run))
        expected.append((f"eeg2text/{row.dataset}/h5", V2_TEXT_ROOT / row.h5))
        if row.words:
            expected.append((f"eeg2text/{row.dataset}/words",
                             V2_TEXT_ROOT / row.words))
    for row in _rag_index().values():
        expected.append((f"rag/{row.dataset}/run",
                         V2_TEXT_ROOT / "outputs" / row.run))
        expected.append((f"rag/{row.dataset}/h5", V2_TEXT_ROOT / row.h5))
    for variant in _section("text", "pretrained"):
        expected.append((f"text/pretrained/{variant}",
                         V2_TEXT_ROOT / text_pretrained(variant)))
    expected.append(("text/labram_default",
                     V2_TEXT_ROOT / text_labram_default()))
    for dataset, row in _video_index().items():
        for name in row.eeg2video_orig_runs:
            expected.append((f"video/{dataset}/eeg2video_orig/{name}",
                             V2_VIDEO_ROOT / "runs" / name))
        expected.append((f"video/{dataset}/eeg2video",
                         V2_VIDEO_ROOT / "runs" / row.eeg2video_run))
        expected.append((f"video/{dataset}/eegvid",
                         V2_VIDEO_ROOT / "runs" / row.eegvid_run))
        expected.append((f"video/{dataset}/h5", V2_VIDEO_ROOT / row.h5))
    avde_root = Path(__file__).resolve().parent / "baselines" / "avde" / "pretrained"
    for key in _section("checkpoints", "avde", "weights"):
        expected.append((f"avde/{key}", avde_root / avde_weight(key)))
    for key in _section("checkpoints", "video"):
        if key != "default_run_name":
            expected.append((f"video/pretrained/{key}", video_checkpoint(key)))
    for key in _section("checkpoints", "metrics"):
        expected.append((f"metrics/{key}", metric_checkpoint(key)))
    return expected


def verify() -> list[tuple[str, Path]]:
    return [(label, path) for label, path in _expected_paths()
            if not path.exists()]


def _main() -> int:
    entries = _expected_paths()
    missing = verify()
    print(f"registry: {MANIFEST_PATH}")
    print(f"entries:  {len(entries)}")
    print(f"missing:  {len(missing)}")
    for label, path in missing:
        print(f"  {label}: {path}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(_main())
