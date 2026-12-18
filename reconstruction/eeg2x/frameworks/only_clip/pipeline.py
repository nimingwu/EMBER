"""Only-CLIP framework: the pipeline implementation."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from eeg2x import encoders as encoder_registry
from eeg2x import noise_control, sources
from eeg2x.data import discover_subject_h5, write_json
from eeg2x.datasets import DatasetSpec
from eeg2x.evaluation.api import evaluate_predictions
from eeg2x.paths import (
    V2_ROOT, V3_ROOT, artifact_dir, h5_dir, require_v3_output,
)
from eeg2x.tasks.image import TASK_IMAGE_GENERATION, eeg_spec_from_h5_files

from .checkpoint import load_only_clip_checkpoint
from .embed import embed_split
from .inference import generate_projected_embeddings, generate_stage

log = logging.getLogger("eeg2x.only_clip.pipeline")


STAGES = ("train", "embed", "project", "generate", "evaluate")


INFERENCE_STAGES = ("embed", "project", "generate", "evaluate")

PROJECTION_TYPE = "atm_linear_projection"
GENERATION_TYPE = "atm_generation"

SEED = 2000


@dataclass
class RunPaths:
    """Source and output paths involved in one run."""

    dataset: str
    encoder: str
    subject: str
    source: Path
    output: Path
    h5: Path
    feature_store: Path
    profile_id: str

    @property
    def generation_checkpoint(self) -> Path:
        """Locally trained weights when present, else the source artifacts.

        ``verify`` compares against the source reference results, so it uses the
        ``source_*`` variants below.
        """
        trained = self.output / "atm_generation" / "model" / "final.pt"
        if trained.is_file():
            return trained
        return self.source / "atm_generation" / "model" / "final.pt"

    @property
    def projection_checkpoint(self) -> Path:
        trained = self.output / "projection" / "model" / "final.pt"
        if trained.is_file():
            return trained
        return self.source / "projection" / "model" / "final.pt"

    @property
    def source_generation_checkpoint(self) -> Path:
        return self.source / "atm_generation" / "model" / "final.pt"

    @property
    def source_projection_checkpoint(self) -> Path:
        return self.source / "projection" / "model" / "final.pt"


def resolve_paths(dataset: DatasetSpec, encoder: str, subject: str) -> RunPaths:
    """Resolve (dataset, encoder, subject) into input/output paths."""
    if subject not in dataset.subjects:
        raise ValueError(
            f"{dataset.name} has no subject {subject!r}; "
            "subject IDs are registered in eeg2x.datasets")
    profile = dataset.profile_for(encoder)
    source = artifact_dir(dataset.name, "only_clip", subject, encoder=encoder)
    output = artifact_dir(dataset.name, "only_clip", subject,
                          encoder=encoder, layout="v3")
    store = _feature_store(dataset, source)

    h5_owner = encoder_registry.resolve(encoder).h5_encoder or encoder
    return RunPaths(dataset=dataset.name, encoder=encoder, subject=subject,
                    source=source, output=output,
                    h5=h5_dir(dataset.name, h5_owner, subject),
                    feature_store=store, profile_id=profile)


def _feature_store(dataset: DatasetSpec, source: Path) -> Path:
    """Locate the stimulus-side CLIP feature store.

    Framework runs on ThingsEEG share a single store
    (``<framework_experiment>/shared_features``); other datasets keep it in
    their own artifact directory.
    """
    shared = (V2_ROOT / "artifacts" / sources.v2("framework_experiment")
              / sources.v2("shared_features_dir") / sources.v2("clip_features"))
    if dataset.name == "thingseeg" and shared.is_file():
        return shared
    local = source / "features" / sources.v2("clip_features")
    if local.is_file():
        return local
    raise FileNotFoundError(
        f"no CLIP feature store for {dataset.name}/{source.name}; looked at "
        f"{shared} and {local}")


def run_inference(paths: RunPaths, *, device: str = "cuda:0",
                  overwrite: bool = False,
                  stages: Sequence[str] = INFERENCE_STAGES,
                  noise: str = "none", noise_seed: int = SEED,
                  distinct_images: int | None = None,
                  epochs: int = 40, batch_size: int = 64,
                  projection_epochs: int = 150,
                  use_source_checkpoints: bool = False) -> Path:
    """Run train (optional) -> embed -> project -> generate -> evaluate.

    ``noise="gaussian"`` is the noise control: all artifacts land under
    ``<clean output>/noise_control/``, and the noise condition requires frozen
    weights.

    ``use_source_checkpoints=True`` reads the source weights, which ``verify``
    uses to compare against the reference results.
    """
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise ValueError(
            f"unsupported stage(s) {unknown}; known: {list(STAGES)}")
    if noise_control.noise_enabled(noise) and "train" in stages:
        raise ValueError(
            "the noise control never trains: weights must be frozen and come "
            "from a clean run")


    output_root = noise_control.resolve_noise_dir(paths.output, noise)
    if noise_control.noise_enabled(noise):
        output_root = require_v3_output(output_root)
        output_root.mkdir(parents=True, exist_ok=True)

    if "train" in stages:
        from .train import train_framework
        projection_checkpoint = train_framework(
            paths, epochs=epochs, batch_size=batch_size,
            projection_epochs=projection_epochs, device=device, overwrite=overwrite)
        if not any(s in stages for s in ("embed", "project", "generate", "evaluate")):
            return projection_checkpoint

    generation_checkpoint = (paths.source_generation_checkpoint
                             if use_source_checkpoints else paths.generation_checkpoint)
    projection_checkpoint = (paths.source_projection_checkpoint
                             if use_source_checkpoints else paths.projection_checkpoint)
    if any(s in stages for s in ("embed", "project", "generate", "evaluate")):
        if not generation_checkpoint.is_file():
            raise FileNotFoundError(f"missing framework checkpoint: {generation_checkpoint}")
    if any(s in stages for s in ("project", "generate", "evaluate")):
        if not projection_checkpoint.is_file():
            raise FileNotFoundError(f"missing projection checkpoint: {projection_checkpoint}")

    model, _ = load_only_clip_checkpoint(generation_checkpoint,
                                         subject_id=paths.subject)
    embeddings: Path | None = None
    predictions: Path | None = None
    images: Path | None = None

    if "embed" in stages:
        embeddings = embed_split(
            model, subject_id=paths.subject, h5_dir=paths.h5,
            feature_store=paths.feature_store, checkpoint=generation_checkpoint,
            output_dir=output_root / "embeddings", split="test",
            profile_id=paths.profile_id, device=device, overwrite=overwrite,
            noise=noise, noise_seed=noise_seed)
    if "project" in stages:
        if embeddings is None:
            embeddings = output_root / "embeddings" / "test_embeddings.h5"
        predictions = generate_projected_embeddings(
            test_embeddings=embeddings,
            projection_checkpoint=projection_checkpoint,
            output_h5=output_root / "projection" / "test_clip_predictions.h5",
            device=device, overwrite=overwrite)
    if "generate" in stages:
        if predictions is None:
            predictions = output_root / "projection" / "test_clip_predictions.h5"
        images = generate_stage(
            stage="clip", subject_id=paths.subject, h5_dir=paths.h5,
            output_dir=output_root / "generation" / "clip",
            image_embedding_predictions=predictions,
            num_inference_steps=4, seed=SEED, device=device,
            overwrite=overwrite, profile_id=paths.profile_id,
            distinct_images=distinct_images)
    if "evaluate" in stages:
        if images is None:
            images = output_root / "generation" / "clip" / "predictions.json"
        evaluation = evaluate_predictions(
            task="image_generation", h5_dir=paths.h5, predictions_path=images,
            output_path=output_root / "evaluation" / "generation_clip.json")
        _write_run_config(paths, output_root, stages=stages, noise=noise,
                          noise_seed=noise_seed,
                          distinct_images=distinct_images)
        if noise_control.noise_enabled(noise):
            _finalize_noise_condition(
                paths, output_root, noise, noise_seed, evaluation,
                distinct_images=distinct_images,
                generation_checkpoint=generation_checkpoint,
                projection_checkpoint=projection_checkpoint)
        return evaluation

    last = images or predictions or embeddings
    if last is None:
        raise ValueError("no stage was run")
    return last


def _write_run_config(paths: RunPaths, output_root: Path, *, stages: Sequence[str],
                      noise: str, noise_seed: int,
                      distinct_images: int | None = None) -> None:
    """Write the task contract and run conditions into ``run_config.json``.

    The record carries the ``eeg2x.tasks`` contract, so the metrics, direction
    and EEG geometry of a report can be reproduced from this one file.
    """
    test_h5 = discover_subject_h5(paths.h5, paths.subject,
                                  profile_id=paths.profile_id, split="test")
    spec = TASK_IMAGE_GENERATION
    eeg = eeg_spec_from_h5_files([str(path) for path in test_h5])
    write_json(output_root / "run_config.json", {
        "experiment_id": output_root.name,
        "dataset": paths.dataset, "subject_id": paths.subject,
        "task": "image_generation", "task_id": spec.task_id,
        "output_type": spec.output_type,
        "model": "only_clip", "encoder": paths.encoder,
        "preprocessing_profile": paths.profile_id,
        "pipeline": ("EEG -> encoder -> Linear ATM head (1024-d) -> "
                     "Linear(1024,1024) replacing the Diffusion Prior -> "
                     "SDXL-Turbo + IP-Adapter (4 steps)"),
        "stages": list(stages),
        "metrics": [spec.primary_metric, *spec.secondary_metrics],
        "lower_is_better": list(spec.lower_is_better),
        "eeg_contract": eeg.to_dict(),
        "noise": noise, "noise_seed": int(noise_seed),
        "distinct_images": distinct_images,
        "seed": SEED,
        "pythonhashseed": int(os.environ.get("PYTHONHASHSEED", SEED)),
        "source_h5": [str(path) for path in test_h5],
        "derived_inputs_used": False,
    })


def _finalize_noise_condition(paths: RunPaths, output_root: Path, noise: str,
                              noise_seed: int, evaluation: Path,
                              distinct_images: int | None = None,
                              generation_checkpoint: Path | None = None,
                              projection_checkpoint: Path | None = None) -> None:
    """Verify the noise injection and write the side-car metadata."""
    clean_images = paths.output / "generation" / "clip" / "images"
    noise_images = output_root / "generation" / "clip" / "images"
    if clean_images.is_dir():
        noise_control.validate_noise_outputs(clean_images, noise_images)
        log.info("noise injection verified: none of the %d images is byte-identical "
                 "to the clean condition", len(list(noise_images.glob("sample-*.png"))))
    else:
        log.warning("no clean image dir to compare against (%s); skipping the "
                    "identical-output assertion", clean_images)

    noise_control.write_noise_meta(
        output_root / "noise_meta.json",
        noise_control.noise_meta(
            noise, noise_seed, model=f"only_clip/{paths.encoder}",
            dataset=paths.dataset, subject=paths.subject,
            profile_id=paths.profile_id, h5_dir=str(paths.h5),
            atm_checkpoint=str(generation_checkpoint or paths.generation_checkpoint),
            projection_checkpoint=str(projection_checkpoint
                                      or paths.projection_checkpoint),
            clean_root=str(paths.output), evaluation=str(evaluation),
            distinct_images=distinct_images))


__all__ = [
    "INFERENCE_STAGES", "PROJECTION_TYPE", "GENERATION_TYPE", "RunPaths",
    "STAGES", "resolve_paths", "run_inference",
]
