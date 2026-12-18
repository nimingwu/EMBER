"""Command-line entry point: list models, run a pipeline, verify results, preprocess data."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Sequence

from .datasets import DATASETS, DatasetSpec, resolve as resolve_dataset
from .paths import V2_ROOT, V3_ROOT, artifact_dir

log = logging.getLogger("eeg2x.cli")

SEED = 2000

def _encoder_registry():
    """Return the encoder registry, loaded on demand."""
    from . import encoders
    return encoders



FRAMEWORKS = ("only_clip", "eeg2video", "glim")

VIDEO_ENCODERS = ("eegnet", "labram", "reve", "luna", "eegvid_nice")

TEXT_ENCODERS = ("glim", "labram", "luna", "reve")

BASELINES = ("atm_full", "avde", "enigma", "dummy",
             "eeg2video_orig", "eegvid_orig", "glim_orig",
             "eeg2text_orig", "rag_orig")

IMPLEMENTED = ("only_clip", "eeg2video", "glim")

IMPLEMENTED_BASELINES = ("atm_full", "enigma", "avde", "eeg2video_orig",
                         "eegvid_orig", "glim_orig", "eeg2text_orig",
                         "rag_orig")

IMAGE_METRICS = ("clip_similarity", "pixcorr", "ssim", "alexnet_2",
                 "alexnet_5", "inception", "swav", "fid")
LOWER_IS_BETTER = frozenset({"swav", "fid"})


def add_noise_arguments(parser: argparse.ArgumentParser) -> None:
    """Add ``--noise`` / ``--noise-seed`` to an inference entry point.

    Delegates to :mod:`eeg2x.noise_control` and passes the global seed so the noise seed
    defaults to the benchmark seed.
    """
    from .noise_control import add_noise_arguments as _add
    _add(parser, seed=SEED)


def _validate_seed(seed: int) -> None:
    if seed != SEED:
        raise ValueError(f"EEG2X-Benchmark fixes the global seed at {SEED}, got {seed}")
    if os.environ.get("PYTHONHASHSEED") != str(SEED):
        raise RuntimeError(
            f"Launch with PYTHONHASHSEED={SEED}; current value is "
            f"{os.environ.get('PYTHONHASHSEED')!r}")


def _preflight(model: str, encoder: str | None = None) -> None:
    """Validate the environment for ``model`` and ``encoder`` before any model runs.

    Exits with the missing-package message from :mod:`eeg2x.environments`.
    """
    try:
        from .environments import require_environment
        require_environment(model, encoder)
    except RuntimeError as exc:
        raise SystemExit(f"error: {exc}") from exc


def _require_encoder(args: argparse.Namespace, *, model: str | None = None,
                     dataset: DatasetSpec | None = None) -> str:
    """Resolve ``--encoder`` for a framework model.

    Rejects ``--encoder`` on baselines, whose encoder is fixed, and validates the value
    against the encoder list of the dataset's task (video, text, or image).
    """
    model = model or getattr(args, "model", "only_clip")
    if model in BASELINES:
        if args.encoder is not None:
            raise SystemExit(
                f"error: {model!r} is a baseline -- its encoder is fixed and "
                f"cannot be swapped. Drop --encoder (got {args.encoder!r}).")
        raise SystemExit(
            f"error: baseline {model!r} is not wired in this milestone; "
            f"implemented: {list(IMPLEMENTED)}")
    if model not in FRAMEWORKS:
        raise SystemExit(
            f"error: unknown model {model!r}; frameworks={list(FRAMEWORKS)} "
            f"baselines={list(BASELINES)}")
    if dataset is not None and dataset.task == "video_generation":
        if args.encoder is None:
            raise SystemExit(
                f"error: {model!r} on {dataset.name} needs --encoder; "
                f"available: {list(VIDEO_ENCODERS)}")
        if args.encoder not in VIDEO_ENCODERS:
            raise SystemExit(
                f"error: unknown video encoder {args.encoder!r}; "
                f"available: {list(VIDEO_ENCODERS)}")
        return args.encoder
    if dataset is not None and dataset.task == "sentence_generation":
        if args.encoder is None:
            raise SystemExit(
                f"error: {model!r} on {dataset.name} needs --encoder; "
                f"available: {list(TEXT_ENCODERS)}")
        if args.encoder not in TEXT_ENCODERS:
            raise SystemExit(
                f"error: unknown text encoder {args.encoder!r}; "
                f"available: {list(TEXT_ENCODERS)}")
        return args.encoder
    if args.encoder is None:
        raise SystemExit(
            f"error: {model!r} needs --encoder; available: "
            f"{_encoder_registry().list_encoders()}")
    spec = _encoder_registry().resolve(args.encoder)
    return spec.name


def _subjects_for(dataset: DatasetSpec, requested: Sequence[str], *,
                  allowed: Sequence[str] | None = None) -> tuple[str, ...]:
    pool = tuple(allowed) if allowed is not None else dataset.subjects
    if list(requested) == ["all"]:
        return pool
    unknown = [s for s in requested if s not in pool]
    if unknown:
        raise SystemExit(
            f"error: {dataset.name} has no subject(s) {unknown}; "
            "the requested subjects are not available for this dataset/model")
    return tuple(str(s) for s in requested)


def _run_trainable_text_baseline(args: argparse.Namespace,
                                 dataset: DatasetSpec) -> Path:
    """Train and/or infer the text baselines that own a training entry point."""
    stages = list(args.stages)
    allowed = {"all", "inference", "train", "generate", "evaluate"}
    unknown = [stage for stage in stages if stage not in allowed]
    if unknown:
        raise SystemExit(
            f"error: unsupported stage(s) {unknown} for {args.model}; "
            "known: all, inference, train, generate, evaluate")
    train = "train" in stages
    inference = any(stage in ("all", "inference", "generate", "evaluate")
                    for stage in stages)
    if not train and not inference:
        raise SystemExit(
            f"error: {args.model} needs at least one of train or inference")
    if train and args.noise != "none":
        raise SystemExit(
            f"error: --noise cannot be combined with {args.model} training")

    last: Path | None = None
    if train:
        if args.model == "eeg2text_orig":
            from .baselines.eeg2text_orig.train import run_training
            last = run_training(
                dataset,
                epochs=args.eeg2text_epochs,
                batch_size=args.eeg2text_batch_size,
                lr=args.eeg2text_lr,
                devices=args.text_devices,
                num_workers=args.text_num_workers,
                limit_train_batches=args.text_limit_train_batches,
                limit_val_batches=args.text_limit_val_batches,
                overwrite=args.overwrite)
        else:
            from .baselines.rag_orig.train import run_training
            last = run_training(
                dataset,
                epochs=args.rag_epochs,
                batch_size=args.rag_batch_size,
                lr=args.rag_lr,
                devices=args.text_devices,
                num_workers=args.text_num_workers,
                limit_train_batches=args.text_limit_train_batches,
                limit_val_batches=args.text_limit_val_batches,
                target_device="cpu",
                overwrite=args.overwrite)
        log.info("training -> %s", last)
    if inference:
        if args.model == "eeg2text_orig":
            from .baselines.eeg2text_orig.runner import run_inference
        else:
            from .baselines.rag_orig.runner import run_inference
        last = run_inference(
            dataset, device=args.device, noise=args.noise,
            noise_seed=args.noise_seed,
            overwrite=args.overwrite or train)
        log.info("evaluation -> %s", last)
    if last is None:
        raise SystemExit(f"error: no subject was run for {args.model}")
    return last


def _run_remaining_baseline(args: argparse.Namespace, dataset: DatasetSpec,
                            subjects: Sequence[str]) -> Path:
    """Train/infer baselines whose implementation lives in their own package."""
    stages = list(args.stages)
    allowed = {"all", "inference", "train", "generate", "evaluate"}
    unknown = [stage for stage in stages if stage not in allowed]
    if unknown:
        raise SystemExit(
            f"error: unsupported stage(s) {unknown} for {args.model}; "
            "known: all, inference, train, generate, evaluate")
    train = "train" in stages
    inference = any(stage in ("all", "inference", "generate", "evaluate")
                    for stage in stages)
    if train and args.noise != "none":
        raise SystemExit(f"error: --noise cannot be combined with {args.model} training")
    last: Path | None = None

    if args.model == "atm_full":
        if not train:
            raise SystemExit(
                "error: atm_full currently has a training/evaluation entry; "
                "run with --stages train")
        from .baselines.atm_full.runner import run_training
        for subject in subjects:
            last = run_training(
                dataset, subject, device=args.device,
                epochs=args.epochs, batch_size=args.batch_size,
                overwrite=args.overwrite)
        return last

    if args.model == "enigma":
        if train:
            from .baselines.enigma.train_v8 import run_training
            for subject in subjects:
                last = run_training(
                    dataset, subject, device=args.device,
                    epochs=args.epochs, batch_size=args.batch_size,
                    overwrite=args.overwrite)
        if inference:
            from .baselines.enigma.runner import run_inference
            for subject in subjects:
                last = run_inference(
                    dataset, subject, device=args.device,
                    overwrite_outputs=args.overwrite, noise=args.noise,
                    noise_seed=args.noise_seed,
                    distinct_images=args.distinct_images)
        return last

    if args.model == "avde":
        if train:
            from .baselines.avde.train_v8 import run_training
            for subject in subjects:
                last = run_training(
                    dataset, subject, device=args.device,
                    overwrite=args.overwrite)
        if inference:
            from .baselines.avde.runner import run_inference
            for subject in subjects:
                last = run_inference(
                    dataset, subject, device=args.device,
                    overwrite_outputs=args.overwrite, noise=args.noise,
                    noise_seed=args.noise_seed,
                    distinct_images=args.distinct_images)
        return last

    if args.model == "glim_orig":
        if train:
            from .baselines.glim_orig.train_v8 import run_training
            last = run_training(
                dataset, epochs=args.text_epochs, devices=args.text_devices,
                num_workers=args.text_num_workers,
                limit_train_batches=args.text_limit_train_batches,
                limit_val_batches=args.text_limit_val_batches,
                early_stop_patience=args.text_early_stop_patience,
                overwrite=args.overwrite)
        if inference:
            from .baselines.glim_orig.runner import run_inference
            last = run_inference(
                dataset, device=args.device, noise=args.noise,
                noise_seed=args.noise_seed, overwrite=args.overwrite or train)
        return last

    if args.model in ("eeg2video_orig", "eegvid_orig"):
        if dataset.task != "video_generation":
            raise SystemExit(f"error: {args.model} only applies to video datasets")
        from . import baselines as _baselines
        if args.model == "eeg2video_orig":
            from .baselines.eeg2video_orig.runner import run_inference
            from .baselines.eeg2video_orig.train_v8 import run_training
        else:
            from .baselines.eegvid_orig.runner import run_inference
            from .baselines.eegvid_orig.train_v8 import run_training
        chosen = subjects
        for subject in chosen:
            if train:
                last = run_training(dataset, subject, overwrite=args.overwrite)
            if inference:
                last = run_inference(
                    dataset, subject, device=args.device, noise=args.noise,
                    noise_seed=args.noise_seed, overwrite=args.overwrite or train)
        return last

    raise SystemExit(f"error: no remaining-baseline dispatcher for {args.model!r}")


def _run_baseline(args: argparse.Namespace, dataset: DatasetSpec,
                  subjects: Sequence[str]) -> Path:
    """Dispatch a baseline run, rejecting ``--encoder`` since baselines fix their encoder."""
    _preflight(args.model)
    if args.encoder is not None:
        raise SystemExit(
            f"error: {args.model!r} is a baseline -- its encoder is fixed and "
            f"cannot be swapped. Drop --encoder (got {args.encoder!r}).")
    if args.model not in IMPLEMENTED_BASELINES:
        raise SystemExit(
            f"error: baseline {args.model!r} is not wired yet; "
            f"implemented: {list(IMPLEMENTED_BASELINES)}")
    if args.model in ("eeg2text_orig", "rag_orig"):
        return _run_trainable_text_baseline(args, dataset)
    if args.model in ("atm_full", "enigma", "avde", "glim_orig",
                      "eeg2video_orig", "eegvid_orig"):
        return _run_remaining_baseline(args, dataset, subjects)
    if args.model == "avde":
        from .baselines.avde.runner import run_inference as avde_inference
        last = None
        for subject in subjects:
            log.info("===== %s / avde / %s =====", dataset.name, subject)
            last = avde_inference(dataset, subject, device=args.device,
                                  overwrite_outputs=args.overwrite,
                                  noise=args.noise, noise_seed=args.noise_seed,
                                  distinct_images=args.distinct_images)
            log.info("evaluation -> %s", last)
        return last
    if args.model == "enigma":
        from .baselines.enigma.runner import run_inference as enigma_inference
        last = None
        for subject in subjects:
            log.info("===== %s / enigma / %s =====", dataset.name, subject)
            last = enigma_inference(dataset, subject, device=args.device,
                                    overwrite_outputs=args.overwrite,
                                    noise=args.noise, noise_seed=args.noise_seed,
                                    distinct_images=args.distinct_images)
            log.info("evaluation -> %s", last)
        return last
    if args.model == "eeg2video_orig":
        if dataset.task != "video_generation":
            raise SystemExit(
                f"error: eeg2video_orig only applies to video datasets; "
                f"{dataset.name!r} is {dataset.task!r}")
        from .baselines.eeg2video_orig.runner import run_inference as paper_inference
        last = None
        for subject in subjects:
            log.info("===== %s / eeg2video_orig / %s =====", dataset.name, subject)
            last = paper_inference(dataset, subject, device=args.device,
                                   noise=args.noise, noise_seed=args.noise_seed,
                                   overwrite=args.overwrite)
            log.info("evaluation -> %s", last)
        return last
    if args.model == "glim_orig":
        if dataset.task != "sentence_generation":
            raise SystemExit(
                f"error: glim_orig only applies to text datasets; "
                f"{dataset.name!r} is {dataset.task!r}")
        from .baselines.glim_orig.runner import run_inference as glim_orig_inference
        log.info("===== %s / glim_orig =====", dataset.name)
        try:
            return glim_orig_inference(
                dataset, device=args.device, noise=args.noise,
                noise_seed=args.noise_seed, overwrite=args.overwrite)
        except KeyError as exc:
            raise SystemExit(f"error: {exc}") from exc
    if args.model in ("eeg2text_orig", "rag_orig"):
        if dataset.task != "sentence_generation":
            raise SystemExit(
                f"error: {args.model} only applies to text datasets; "
                f"{dataset.name!r} is {dataset.task!r}")
        if args.model == "eeg2text_orig":
            from .baselines.eeg2text_orig.runner import run_inference as fn
        else:
            from .baselines.rag_orig.runner import run_inference as fn
        log.info("===== %s / %s =====", dataset.name, args.model)
        try:
            return fn(dataset, device=args.device, noise=args.noise,
                      noise_seed=args.noise_seed, overwrite=args.overwrite)
        except KeyError as exc:
            raise SystemExit(f"error: {exc}") from exc
    if args.model == "eegvid_orig":
        if dataset.task != "video_generation":
            raise SystemExit(
                f"error: eegvid_orig only applies to video datasets; "
                f"{dataset.name!r} is {dataset.task!r}")
        from .baselines.eegvid_orig.runner import (
            available_subjects, run_inference as eegvid_inference,
        )
        allowed = available_subjects(dataset.name)
        if list(args.subjects) == ["all"]:
            chosen = allowed
        else:
            bad = [s for s in subjects if s not in allowed]
            if bad:
                raise SystemExit(
                    f"error: {dataset.name} EEGVid Orig. only retains "
                    f"{list(allowed)}; got {bad}")
            chosen = tuple(subjects)
        last = None
        for subject in chosen:
            log.info("===== %s / eegvid_orig / %s =====", dataset.name, subject)
            last = eegvid_inference(dataset, subject, device=args.device,
                                    noise=args.noise, noise_seed=args.noise_seed,
                                    overwrite=args.overwrite)
            log.info("evaluation -> %s", last)
        return last
    raise SystemExit(f"error: no dispatcher for {args.model!r}")


def _run_video(args: argparse.Namespace, dataset: DatasetSpec,
               subjects: Sequence[str]) -> Path:
    """Video framework: train, generate, evaluate, with a swappable encoder."""
    if args.model != "eeg2video":
        raise SystemExit(
            f"error: {dataset.name!r} is a video dataset; use "
            f"--model eeg2video (got {args.model!r})")
    encoder = _require_encoder(args, model="eeg2video", dataset=dataset)
    _preflight("eeg2video", encoder)
    from .frameworks.eeg2video.pipeline import (
        INFERENCE_STAGES, resolve_paths, run_inference, run_training,
    )
    stages: list[str] = []
    for stage in args.stages:
        if stage in ("all", "inference"):
            stages.extend(INFERENCE_STAGES)
        elif stage in ("train", *INFERENCE_STAGES):
            stages.append(stage)
        else:
            raise SystemExit(
                f"error: unsupported video stage {stage!r}; known: train, "
                + ", ".join(INFERENCE_STAGES))
    stages = list(dict.fromkeys(stages))
    train = "train" in stages
    inference = tuple(s for s in stages if s in INFERENCE_STAGES)
    if train and args.noise != "none":
        raise SystemExit("error: --noise cannot be combined with video training")

    last: Path | None = None
    for subject in subjects:
        paths = resolve_paths(dataset, encoder, subject)
        log.info("===== %s / eeg2video / %s / %s =====",
                 dataset.name, encoder, subject)
        if train:
            last = run_training(
                paths, device=args.device,
                stage_one_epochs=args.video_stage_one_epochs,
                stage_two_epochs=args.video_stage_two_epochs,
                batch_size=args.video_batch_size)
            log.info("training -> %s", last)
        if inference:
            last = run_inference(
                paths, device=args.device,
                generator_dtype=args.generator_dtype,
                noise=args.noise, noise_seed=args.noise_seed,
                overwrite=args.overwrite, stages=inference)
            log.info("evaluation -> %s", last)
    if last is None:
        raise SystemExit("error: no subject was run")
    return last


def _run_text(args: argparse.Namespace, dataset: DatasetSpec,
              subjects: Sequence[str]) -> Path:
    """Text framework: optional training, then generation and evaluation over the test split."""
    if args.model != "glim":
        raise SystemExit(
            f"error: {dataset.name!r} is a text dataset; use --model glim "
            f"(got {args.model!r})")
    encoder = _require_encoder(args, model="glim", dataset=dataset)
    _preflight("glim", encoder)
    from .frameworks.glim.pipeline import (
        resolve_paths, run_inference, run_training,
    )
    supported = {"all", "inference", "train", "generate", "evaluate"}
    unknown = [stage for stage in args.stages if stage not in supported]
    if unknown:
        raise SystemExit(
            f"error: unsupported text stage(s) {unknown}; known: "
            "all, inference, train, generate, evaluate")
    train = "train" in args.stages
    inference = any(stage in ("all", "inference", "generate", "evaluate")
                    for stage in args.stages)
    if not train and not inference:
        raise SystemExit("error: text run needs at least one of train or inference")
    if train and args.noise != "none":
        raise SystemExit("error: --noise cannot be combined with text training")
    if list(args.subjects) != ["all"]:
        log.warning("text runs process the whole test split of %s; "
                    "--subjects is ignored", dataset.name)
    paths = resolve_paths(dataset, encoder)
    last: Path | None = None
    if train:
        last = run_training(
            paths, epochs=args.text_epochs,
            batch_size=args.text_batch_size,
            val_batch_size=args.text_val_batch_size,
            accumulate_grad_batches=args.text_accumulate_grad_batches,
            devices=args.text_devices,
            limit_train_batches=args.text_limit_train_batches,
            limit_val_batches=args.text_limit_val_batches,
            num_workers=args.text_num_workers,
            early_stop_patience=args.text_early_stop_patience,
            early_stop_min_delta=args.text_early_stop_min_delta,
            overwrite=args.overwrite)
        log.info("training -> %s", last)
    if inference:
        last = run_inference(
            paths, device=args.device, noise=args.noise,
            noise_seed=args.noise_seed, overwrite=args.overwrite)
        log.info("evaluation -> %s", last)
    return last


def _run(args: argparse.Namespace) -> Path:
    dataset = resolve_dataset(args.dataset)
    if args.model == "eegvid_orig" and dataset.task == "video_generation":
        from .baselines.eegvid_orig.runner import available_subjects
        subjects = _subjects_for(
            dataset, args.subjects,
            allowed=available_subjects(dataset.name))
    else:
        subjects = _subjects_for(dataset, args.subjects)
    if args.distinct_images is not None and args.noise == "none":
        raise SystemExit(
            "error: --distinct-images only applies to the noise control "
            "(predictions are meaningless there, so reusing images is allowed). "
            "Clean runs must generate every row.")
    if args.model in BASELINES:
        return _run_baseline(args, dataset, subjects)
    if dataset.task == "sentence_generation":
        return _run_text(args, dataset, subjects)
    if dataset.task == "video_generation":
        return _run_video(args, dataset, subjects)

    if args.encoder:
        _preflight(args.model, args.encoder)
    encoder = _require_encoder(args, dataset=dataset)
    _preflight(args.model, encoder)
    from .frameworks.only_clip.pipeline import (
        INFERENCE_STAGES, resolve_paths, run_inference,
    )


    requested = list(args.stages)
    if "all" in requested:
        requested = list(INFERENCE_STAGES)
    if "inference" in requested:
        requested = [s for s in requested if s != "inference"]
        requested.extend(INFERENCE_STAGES)
    stages = tuple(dict.fromkeys(requested))
    last: Path | None = None
    for subject in subjects:
        paths = resolve_paths(dataset, encoder, subject)
        log.info("===== %s / %s / %s =====", dataset.name, encoder, subject)
        last = run_inference(paths, device=args.device, overwrite=args.overwrite,
                             stages=stages, noise=args.noise,
                             noise_seed=args.noise_seed,
                             distinct_images=args.distinct_images,
                             epochs=args.epochs, batch_size=args.batch_size,
                             projection_epochs=args.projection_epochs)
        log.info("last artifact -> %s", last)
    if last is None:
        raise SystemExit("error: no subject was run")
    return last


def _read_metrics(path: Path) -> dict:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    return next(iter(report["datasets"].values()))["metrics"]


def _verify(args: argparse.Namespace) -> int:
    """Run inference once, then compare its metrics against the reference run."""
    from .frameworks.only_clip.pipeline import resolve_paths, run_inference

    encoder = _require_encoder(args, model="only_clip")
    dataset = resolve_dataset(args.dataset)
    subject = _subjects_for(dataset, [args.subject])[0]
    paths = resolve_paths(dataset, encoder, subject)

    v3_report = run_inference(paths, device=args.device, overwrite=True,
                              noise=args.noise, noise_seed=args.noise_seed,
                              use_source_checkpoints=True)

    from . import noise_control as _noise
    reference_root = _noise.resolve_noise_dir(paths.source, args.noise)
    reference = reference_root / "evaluation" / "generation_clip.json"
    if not reference.is_file():
        raise SystemExit(f"error: no v2 reference at {reference}")
    got = _read_metrics(v3_report)
    ref = _read_metrics(reference)
    condition = "" if args.noise == "none" else f" [{args.noise}]"
    print(f"\n=== v3 vs v2  {dataset.name} / {encoder} / {subject}{condition} ===")
    print(f"{'metric':18s} {'v2 (reference)':>16s} {'v3':>16s} {'diff':>12s}")
    worst = 0.0
    for name in IMAGE_METRICS:
        a = float(ref[name]); b = float(got[name])

        diff = abs(b - a) if name != "fid" else abs(b - a) / max(abs(a), 1e-9)
        worst = max(worst, diff)
        flag = "" if diff <= args.tolerance else "  <-- over tolerance"
        print(f"{name:18s} {a:16.6f} {b:16.6f} {diff:12.2e}{flag}")
    ok = worst <= args.tolerance
    print(f"\n{'PASS' if ok else 'FAIL'}: worst diff {worst:.2e} "
          f"(tolerance {args.tolerance:.0e})")
    return 0 if ok else 1


def _preprocess(args: argparse.Namespace) -> int:
    """Run preprocessing: one module per dataset, branched by profile (see
    eeg2x.preprocessing)."""
    from .preprocessing import preprocess

    dataset = resolve_dataset(args.dataset)
    encoder = _require_encoder(args, dataset=dataset)
    subjects = _subjects_for(dataset, args.subjects)


    batch_task = dataset.task in ("video_generation", "sentence_generation")
    out_root = (V3_ROOT / "h5" / dataset.name
                if batch_task else V3_ROOT / "h5" / dataset.name / encoder)
    for subject in subjects:
        log.info("===== preprocess %s / %s / %s =====", dataset.name, encoder, subject)
        target = out_root if batch_task else out_root / subject
        preprocess(dataset, encoder, subject,
                   out_dir=target,
                   data_root=args.data_root,
                   overwrite=args.overwrite)
    log.info("HDF5 -> %s", out_root)
    return 0


def _env(args: argparse.Namespace) -> int:
    from .environments import report

    data = report()
    if args.json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return 0
    print(f"interpreter: {data['executable']}")
    print(f"python:      {data['python']}")
    print("environments:")
    for name, info in data["environments"].items():
        mark = "OK    " if info["ok"] else "MISSING"
        missing = "" if info["ok"] else "  " + ", ".join(info["missing"])
        print(f"  {name:18s} {mark}{missing}")
    print("runnable here:")
    for key, info in data["runnable"].items():
        mark = "yes" if info["ok"] else "no "
        print(f"  {key:22s} {mark}  envs={info['environments']}")
    return 0


def _list(_args: argparse.Namespace) -> int:
    print("frameworks (encoder swappable):")
    for name in FRAMEWORKS:
        mark = "" if name in IMPLEMENTED else "   [not wired yet]"
        print(f"  {name}{mark}")
    print("baselines (encoder fixed):")
    for name in BASELINES:
        mark = "" if name in IMPLEMENTED_BASELINES else "   [not wired yet]"
        print(f"  {name}{mark}")
    print("encoders:")
    for name in _encoder_registry().list_encoders():
        spec = _encoder_registry().ENCODERS[name]
        if spec.learning_rate is None:
            lr = "framework default lr"
        elif spec.learning_rate_datasets is None:
            lr = f"lr={spec.learning_rate:g} (all datasets)"
        else:
            lr = (f"lr={spec.learning_rate:g} "
                  f"({', '.join(spec.learning_rate_datasets)} only)")
        print(f"  {name:12s} feature_dim={str(spec.feature_dim):5s}  {lr}")
    print("video encoders:")
    print(f"  {', '.join(VIDEO_ENCODERS)}")
    print("datasets:")
    for spec in DATASETS.values():
        print(f"  {spec.name:18s} [{spec.task}]")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmark.py", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run one pipeline")
    run.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    run.add_argument("--model", required=True, choices=[*FRAMEWORKS, *BASELINES])
    run.add_argument("--encoder", default=None)
    run.add_argument("--subjects", nargs="+", default=["all"])
    run.add_argument("--stages", nargs="+", default=["all"],
                     choices=["all", "inference", "embed", "project",
                              "generate", "evaluate", "train", "preprocess"])
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--seed", type=int, default=SEED)
    run.add_argument("--overwrite", action="store_true")
    run.add_argument("--generator-dtype", default="float16",
                     choices=["float32", "fp32", "float16", "fp16",
                              "bfloat16", "bf16"],
                     help="video generator precision; published video results use fp16")
    add_noise_arguments(run)
    run.add_argument("--epochs", type=int, default=40,
                     help="train stage: epochs for encoder + ATM head")
    run.add_argument("--batch-size", type=int, default=64,
                     help="train stage: batch size for encoder training")
    run.add_argument("--projection-epochs", type=int, default=150,
                     help="train stage: epochs for the Linear projection head")
    run.add_argument("--video-stage-one-epochs", type=int, default=200,
                     help="video train: epochs for stage one (encoder + projection head)")
    run.add_argument("--video-stage-two-epochs", type=int, default=150,
                     help="video train: epochs for stage two (tokenwise Linear adapter)")
    run.add_argument("--video-batch-size", type=int, default=32,
                     help="video training batch size; paper default is 32")
    run.add_argument("--text-epochs", type=int, default=200,
                     help="number of epochs for text train")
    run.add_argument("--text-batch-size", type=int, default=None,
                     help="text training micro-batch; defaults to bsz_train from the source checkpoint")
    run.add_argument("--text-val-batch-size", type=int, default=None,
                     help="text validation batch size; defaults to bsz_val from the source checkpoint")
    run.add_argument("--text-accumulate-grad-batches", type=int, default=None,
                     help="gradient accumulation; by default computed for an effective batch of 576")
    run.add_argument("--text-devices", type=int, default=1,
                     help="number of GPUs for text training; formal training usually uses 4")
    run.add_argument("--text-limit-train-batches", type=int, default=None,
                     help="only run the first N training batches (for smoke tests)")
    run.add_argument("--text-limit-val-batches", type=int, default=None,
                     help="only run the first N validation batches (for smoke tests)")
    run.add_argument("--text-num-workers", type=int, default=2,
                     help="number of text DataLoader workers")
    run.add_argument("--text-early-stop-patience", type=int, default=15,
                     help="text early-stopping patience; monitors val/loss_total, <=0 disables it")
    run.add_argument("--text-early-stop-min-delta", type=float, default=1e-4,
                     help="minimum improvement for text early stopping")
    run.add_argument("--eeg2text-epochs", type=int, default=30,
                     help="EEG-To-Text training epochs; original one-step config is 30")
    run.add_argument("--eeg2text-batch-size", type=int, default=32,
                     help="EEG-To-Text micro-batch; original config is 32")
    run.add_argument("--eeg2text-lr", type=float, default=5e-7,
                     help="EEG-To-Text SGD learning rate; original one-step config is 5e-7")
    run.add_argument("--rag-epochs", type=int, default=200,
                     help="RAG EEG encoder training epochs")
    run.add_argument("--rag-batch-size", type=int, default=32,
                     help="RAG EEG encoder micro-batch")
    run.add_argument("--rag-lr", type=float, default=1e-3,
                     help="RAG EEG encoder AdamW learning rate")
    run.add_argument(
        "--distinct-images", type=int, default=None,
        help="time-saving mode for noise control: only really generate the first N images, "
             "reuse image (row %% N) for the rest. Not allowed in the clean condition -- "
             "there every row is stimulus-specific and cannot be copied")

    verify = sub.add_parser("verify", help="run inference and compare against v2 evaluation results")
    verify.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    verify.add_argument("--encoder", required=True)
    verify.add_argument("--subject", required=True)
    verify.add_argument("--device", default="cuda:0")
    add_noise_arguments(verify)
    verify.add_argument("--seed", type=int, default=SEED)
    verify.add_argument("--tolerance", type=float, default=2e-2,
                        help="absolute-diff tolerance (relative for fid). Cross-machine "
                             "fp drift measured at 8.5e-4 (embedding) -> 7.8e-3 (projection) "
                             "-> 1.2e-2 (inception, worst of 5 encoders).")
    verify.add_argument("--against", default="v2", choices=["v2"])

    pre = sub.add_parser("preprocess", help="generate HDF5 according to the profile")
    pre.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    pre.add_argument("--encoder", required=True)
    pre.add_argument("--subjects", nargs="+", default=["all"])
    pre.add_argument("--data-root", default=None)
    pre.add_argument("--seed", type=int, default=SEED)
    pre.add_argument("--overwrite", action="store_true")

    env = sub.add_parser("env", help="print environments, package versions and models available to the current interpreter")
    env.add_argument("--json", action="store_true", help="output machine-readable JSON")

    sub.add_parser("list", help="list available models/encoders/datasets")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
    if args.command == "list":
        return _list(args)
    if args.command == "env":
        return _env(args)
    _validate_seed(args.seed)
    if args.command == "run":
        _run(args)
        return 0
    if args.command == "preprocess":
        return _preprocess(args)
    if args.command == "verify":
        return _verify(args)
    raise SystemExit(f"error: unknown command {args.command!r}")


if __name__ == "__main__":
    sys.exit(main())
