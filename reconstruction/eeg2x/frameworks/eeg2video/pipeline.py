"""Orchestration for the EEG-to-Video framework: train -> generate -> evaluate.

Training logic lives in ``eeg2x.frameworks.eeg2video.core.scheme_d_training``;
because the video config module snapshots directory environment variables at
import time, training is run by
:mod:`eeg2x.frameworks.eeg2video.train_entry` in a separate subprocess that the
CLI dispatches through :func:`run_training`. Inference uses the trained
checkpoint when it is complete, else the source track.

The target space is a CLIP text context ``[B, T_text, D_text]`` and the
generator is AnimateDiff. The video branch stores raw amplitude EEG, and its
noise control samples from each trial's own mean and variance; see
``eeg2x.frameworks.eeg2video.noise``.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import h5py

from eeg2x.data import write_json
from eeg2x.datasets import DatasetSpec
from eeg2x.evaluation.api import evaluate_predictions
from eeg2x.paths import (
    V3_ROOT, require_v3_output, video_artifact_dir, video_dataset_id,
    video_h5_dir,
)
from eeg2x.protocol import SEED

from . import noise as video_noise

log = logging.getLogger("eeg2x.eeg2video.pipeline")

STAGES = ("generate", "evaluate")
INFERENCE_STAGES = STAGES


@dataclass
class RunPaths:
    """Source and output directories involved in one video run."""

    dataset: str
    encoder: str
    subject: str
    dataset_id: str
    source: Path
    output: Path
    h5: Path

    @property
    def checkpoint_dir(self) -> Path:
        return self.source / "checkpoints"

    @property
    def trained_checkpoint_dir(self) -> Path:
        return self.output / "checkpoints"

    @property
    def active_checkpoint_dir(self) -> Path:
        """The complete trained track when present, else the source track."""
        trained = self.trained_checkpoint_dir
        required = (
            "stage_one.pt", "stage_one.complete.json",
            "stage_two_linear.pt", "stage_two_linear.complete.json",
        )
        if all((trained / name).is_file() for name in required):
            return trained
        return self.checkpoint_dir

    @property
    def test_h5(self) -> Path:
        return self.h5 / f"{self.dataset_id}_{self.subject}_test_epoched.h5"


def resolve_paths(dataset: DatasetSpec, encoder: str, subject: str) -> RunPaths:
    if subject not in dataset.subjects:
        raise ValueError(
            f"{dataset.name} has no subject {subject!r}; "
            "subject IDs are registered in eeg2x.datasets")
    source = video_artifact_dir(dataset.name, encoder, subject)
    output = V3_ROOT / "artifacts" / dataset.name / "eeg2video" / subject / encoder
    return RunPaths(dataset=dataset.name, encoder=encoder, subject=subject,
                    dataset_id=video_dataset_id(dataset.name),
                    source=source, output=output,
                    h5=video_h5_dir(dataset.name, encoder))


def _set_track_env(paths: RunPaths, output_root: Path,
                   *, checkpoint_dir: Path | None = None) -> None:
    """Pin the video framework's directory environment variables before import.

    ``eeg2x.frameworks.eeg2video.core.config`` snapshots these variables at
    import time; the explicit ``checkpoint_dir`` and ``output_dir`` stay
    authoritative while the shared cache directories are scoped per run.
    """
    number = str(paths.subject).split("-")[-1].lstrip("0") or "1"
    os.environ["EEG2VIDEO_SUBJECT"] = number
    os.environ["EEG2VIDEO_RUN_ROOT"] = str((output_root / "work" / paths.subject).resolve())
    os.environ["EEG2VIDEO_CHECKPOINT_ROOT"] = str(
        (checkpoint_dir or paths.active_checkpoint_dir).resolve())
    os.environ["EEG2VIDEO_SHARED_RUN_ROOT"] = str((output_root / "work" / "shared").resolve())


def load_test_samples(paths: RunPaths, limit: int | None = None) -> List[Any]:
    """Convert each row of the test set into ``eeg2x.tasks.video.VideoSample``.

    ``limit`` caps the number of rows converted, which supports quick smoke runs
    of the generation side against the full ground truth.
    """
    from eeg2x.tasks.video import VideoSample

    h5_path = paths.test_h5
    if not h5_path.is_file():
        raise FileNotFoundError(f"missing video test HDF5 {h5_path}")
    with h5py.File(h5_path, "r") as h5:
        n = int(h5.attrs["n_epochs"])
        if limit is not None:
            n = min(n, int(limit))
        return [VideoSample.from_h5_row(h5, row, h5_path=h5_path)
                for row in range(n)]


def _scoped_h5_dir(paths: RunPaths, output_root: Path) -> Path:
    """A directory containing only this subject's test H5.

    ``evaluate_predictions`` takes a directory, so the test H5 is linked into a
    per-run scope. The symlink keeps the resolved path unchanged, so ``h5://``
    references still match.
    """
    scope = output_root / "eval_h5"
    scope.mkdir(parents=True, exist_ok=True)
    link = scope / paths.test_h5.name
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(paths.test_h5.resolve())
    return scope


def _eeg_contract(h5_path: Path) -> Dict[str, Any]:
    """Read the EEG geometry actually used by this run from the test H5."""
    with h5py.File(h5_path, "r") as h5:
        data = h5["data"] if "data" in h5 else h5["eeg"]
        return {
            "shape": [int(data.shape[1]), int(data.shape[2])],
            "sampling_rate_hz": float(h5.attrs["sampling_rate"]),
            "n_channels": int(h5.attrs["n_channels"]),
            "channels": [c.decode() if isinstance(c, bytes) else str(c)
                         for c in h5["channel_names"][:]],
            "n_epochs": int(h5.attrs["n_epochs"]),
            "data_ref": f"h5://{h5_path.name}#data[row]",
        }


def run_inference(paths: RunPaths, *, device: str = "cuda:0",
                  generator_dtype: str = "float16",
                  noise: str = "none", noise_seed: int = SEED,
                  overwrite: bool = False,
                  stages: Sequence[str] = INFERENCE_STAGES,
                  export_videos: bool = False,
                  limit: int | None = None) -> Path:
    """Run generate -> evaluate and return the evaluation JSON path.

    With ``noise="gaussian"``, artifacts land under
    ``<clean output>/noise_control/`` while the weights are read from the same
    checkpoint directory.
    """
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise ValueError(f"unsupported video stage(s) {unknown}; known: {list(STAGES)}")
    checkpoint_dir = paths.active_checkpoint_dir
    for required in (checkpoint_dir / "stage_one.pt",
                     checkpoint_dir / "stage_two_linear.pt"):
        if not required.is_file():
            raise FileNotFoundError(
                f"missing video checkpoint {required}; run the training stage "
                "or place a complete v2 track under EEG2X_V2_VIDEO_ROOT")

    output_root = require_v3_output(paths.output)
    if noise != "none":

        output_root = require_v3_output(output_root / "noise_control")
    output_root.mkdir(parents=True, exist_ok=True)
    video_noise.configure(noise, noise_seed)
    _set_track_env(paths, output_root, checkpoint_dir=checkpoint_dir)

    generation_dir = output_root / "generation"
    predictions_path = generation_dir / "predictions.json"
    frames_path = generation_dir / "generated_frames.uint8.npy"

    if "generate" in stages:
        if not (predictions_path.is_file() and frames_path.is_file() and not overwrite):
            samples = load_test_samples(paths, limit=limit)
            from .model import EEG2VideoModel

            model = EEG2VideoModel({
                "h5_dir": str(paths.h5),
                "subject_id": paths.subject,
                "encoder": paths.encoder,
                "dataset_id": paths.dataset_id,
                "checkpoint_dir": str(checkpoint_dir),
                "output_dir": str(generation_dir),
                "generator_dtype": generator_dtype,
                "export_videos": export_videos,
            })
            generated = model.generate(samples)
            predictions = {item["sample_id"]: {"path": item["path"]}
                           for item in generated}
            if len(predictions) != len(samples):
                raise RuntimeError(
                    f"model returned {len(predictions)} predictions for "
                    f"{len(samples)} samples")
            write_json(predictions_path, {"predictions": predictions})
            if video_noise.enabled():
                video_noise.write_meta(predictions_path, encoder=paths.encoder,
                                       subject=paths.subject,
                                       dataset_id=paths.dataset_id,
                                       generator_dtype=generator_dtype)
        else:
            log.info("reusing generated clips: %s", predictions_path)

    if "evaluate" not in stages:
        return predictions_path

    if not predictions_path.is_file():
        raise FileNotFoundError(
            f"no predictions to evaluate at {predictions_path}; run the "
            "'generate' stage first")

    evaluation = evaluate_predictions(
        task="video_generation",
        h5_dir=_scoped_h5_dir(paths, output_root),
        predictions_path=predictions_path,
        output_path=output_root / "evaluation" / "generation_video.json",
        metrics=None)

    contract = _eeg_contract(paths.test_h5)
    write_json(output_root / "run_config.json", {
        "experiment_id": output_root.name,
        "dataset": paths.dataset, "subject_id": paths.subject,
        "task": "video_generation", "model": "eeg2video",
        "encoder": paths.encoder,
        "pipeline": ("EEG -> encoder over windows -> mean over windows -> "
                     "projection to CLIP text context [77,768] -> "
                     "AnimateDiff"),
        "generator_dtype": generator_dtype,
        "metrics": ["video_2way_accuracy", "video_40way_accuracy",
                    "frame_2way_accuracy", "frame_40way_accuracy",
                    "video_ssim", "video_psnr", "video_hue_pcc"],
        "noise": noise, "noise_seed": int(noise_seed),
        "eeg_contract": contract,
        "seed": SEED,
        "checkpoint_dir": str(checkpoint_dir),
        "source_h5": [str(paths.test_h5)],
        "derived_inputs_used": False,
    })
    return evaluation


def run_training(paths: RunPaths, *, device: str = "cuda:0",
                 stage_one_epochs: int = 200, stage_two_epochs: int = 150,
                 batch_size: int = 32) -> Path:
    """Train both Scheme D stages and return ``training_result.json``.

    Training runs in a fresh ``train_entry`` subprocess because the video
    configuration snapshots its checkpoint/run roots at import time; the parent
    process keeps each subject and encoder on its own checkpoint root.
    """
    output_root = require_v3_output(paths.output)
    output_root.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_root / "checkpoints"
    work_dir = output_root / "work"
    result_json = output_root / "training_result.json"

    command = [
        sys.executable, "-m", "eeg2x.frameworks.eeg2video.train_entry",
        "--encoder", paths.encoder,
        "--subject", paths.subject,
        "--dataset-id", paths.dataset_id,
        "--h5-dir", str(paths.h5),
        "--checkpoint-dir", str(checkpoint_dir),
        "--work-dir", str(work_dir),
        "--device", device,
        "--stage-one-epochs", str(int(stage_one_epochs)),
        "--stage-two-epochs", str(int(stage_two_epochs)),
        "--batch-size", str(int(batch_size)),
        "--result-json", str(result_json),
    ]
    log.info("training %s/%s/%s -> %s", paths.dataset, paths.encoder,
             paths.subject, checkpoint_dir)
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "2000"
    completed = subprocess.run(command, cwd=str(V3_ROOT), env=env)
    if completed.returncode != 0:
        raise RuntimeError(
            f"video training failed with exit code {completed.returncode}: "
            + " ".join(command))
    if not result_json.is_file():
        raise FileNotFoundError(
            f"training subprocess exited successfully but wrote no {result_json}")

    write_json(output_root / "train_config.json", {
        "experiment_id": output_root.name,
        "dataset": paths.dataset, "subject_id": paths.subject,
        "task": "video_generation", "model": "eeg2video",
        "encoder": paths.encoder,
        "h5_dir": str(paths.h5),
        "checkpoint_dir": str(checkpoint_dir),
        "work_dir": str(work_dir),
        "stage_one_epochs": int(stage_one_epochs),
        "stage_two_epochs": int(stage_two_epochs),
        "batch_size": int(batch_size),
        "device": device, "seed": SEED,
        "derived_inputs_used": False,
    })
    return result_json


__all__ = [
    "INFERENCE_STAGES", "RunPaths", "STAGES", "load_test_samples",
    "resolve_paths", "run_inference", "run_training",
]
