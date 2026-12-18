"""Small CLI helpers for dataset adapters that use the shared NeuralBench runner."""

from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path
import pandas as pd
import yaml
from .config import CLASSIC_MODELS, FOUNDATION_MODELS
from .io import read_json
from .reporting import METRIC, check_cache


def load(path: str | Path, dataset_id: str, adapter_root: Path) -> dict:
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if cfg.get("schema_version") != 1 or cfg.get("dataset_id") != dataset_id:
        raise ValueError(f"Expected schema_version 1 and dataset_id {dataset_id}")
    if not cfg.get("models") or set(cfg["models"]) - set(CLASSIC_MODELS + FOUNDATION_MODELS):
        raise ValueError("Choose models from the 11 NeuralBench models")
    if (
        len(set(cfg["models"])) != len(cfg["models"])
        or not cfg.get("seeds")
        or len(set(cfg["seeds"])) != len(cfg["seeds"])
    ):
        raise ValueError("Models and seeds must be nonempty and unique")
    if cfg["training"]["foundation_input"] != "source_then_resample":
        raise ValueError("Unsupported foundation input protocol")
    for key in ("cache_root", "output_root", "upstream_root", "dataset_root", "author_code_root"):
        if key in cfg:
            cfg[key] = str((path.parent / cfg[key]).resolve())
    for key in ("preprocessed_root", "stimulus_manifest", "source_material", "montage_file"):
        if key in cfg["data"]:
            cfg["data"][key] = str((path.parent / cfg["data"][key]).resolve())
    cfg["datasets"] = {dataset_id: {"modality": "text", "text_model_name": "bert-base-chinese"}}
    return cfg


def summary(cfg: dict) -> dict:
    root = Path(cfg["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    completed, missing, protocols = ([], [], set())
    for model in cfg["models"]:
        for seed in cfg["seeds"]:
            run_id = f"{cfg['dataset_id']}/{model}/seed-{seed}"
            folder = root / run_id
            if (
                not (folder / "status.json").is_file()
                or read_json(folder / "status.json")["status"] != "complete"
            ):
                missing.append(run_id)
                continue
            result = read_json(folder / "metrics.json")
            snapshot = read_json(folder / "experiment.json")
            protocols.add(json.dumps(snapshot["config"]["training"], sort_keys=True))
            if (result["dataset"], result["model"], result["seed"]) != (
                cfg["dataset_id"],
                model,
                seed,
            ):
                raise ValueError(f"Run identity mismatch: {folder}")
            completed.append(result)
    if len(protocols) > 1:
        raise ValueError("Cannot combine different training settings")
    if completed:
        table = pd.DataFrame(completed)
        if table.cache_id.nunique() != 1:
            raise ValueError("Cannot combine runs from different prepared caches")
        table.to_csv(root / "per_seed.csv", index=False)
        stats = table.groupby(["dataset", "model"])[METRIC].agg(["count", "mean", "std", "sem"])
        stats["expected_seeds"] = len(cfg["seeds"])
        stats["complete"] = stats["count"] == len(cfg["seeds"])
        stats.to_csv(root / "per_dataset_model.csv")
    return {"complete": len(completed), "missing": missing}


def main(dataset_id: str, adapter_root: Path, prepare, preprocess=None, target_extractor=None):
    parser = argparse.ArgumentParser(description=f"{dataset_id} EEG-to-text retrieval")
    parser.add_argument(
        "--config", default=str(adapter_root.parents[1] / "config" / "benchmark.yaml")
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "prepare", "check", "summary"):
        sub.add_parser(name)
    targets_parser = sub.add_parser("targets")
    targets_parser.add_argument("--device", default="cuda")
    targets_parser.add_argument("--batch-size", type=int, default=8)
    if preprocess is not None:
        sub.add_parser("preprocess")
    run_parser = sub.add_parser("run")
    run_parser.add_argument("model")
    run_parser.add_argument("--seed", type=int, required=True)
    run_parser.add_argument("--device", default="cuda")
    run_parser.add_argument("--resume-checkpoint", type=Path)
    grid_parser = sub.add_parser("grid")
    grid_parser.add_argument("--model")
    grid_parser.add_argument("--device", default="cuda")
    eval_parser = sub.add_parser("evaluate")
    eval_parser.add_argument("model")
    eval_parser.add_argument("--seed", type=int, required=True)
    eval_parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cfg = load(args.config, dataset_id, adapter_root)
    if args.command == "plan":
        result = {
            "dataset": dataset_id,
            "data": cfg["data"],
            "models": cfg["models"],
            "seeds": cfg["seeds"],
            "runs": len(cfg["models"]) * len(cfg["seeds"]),
        }
    elif args.command == "prepare":
        result = prepare(cfg)
    elif args.command == "preprocess":
        result = preprocess(cfg)
    elif args.command == "check":
        result = check_cache(cfg, dataset_id)
    elif args.command == "targets":
        if target_extractor is None:
            from .targets import extract_targets

            result = extract_targets(cfg, dataset_id, args.device, args.batch_size)
        else:
            result = target_extractor(cfg, args.device, args.batch_size)
    elif args.command == "run":
        from .training import run

        result = run(
            cfg,
            dataset_id,
            args.model,
            args.seed,
            args.device,
            resume_checkpoint=args.resume_checkpoint,
        )
    elif args.command == "grid":
        selected = [args.model] if args.model else cfg["models"]
        if set(selected) - set(cfg["models"]):
            raise ValueError("grid model is outside the configured matrix")
        completed = 0
        for model in selected:
            for seed in cfg["seeds"]:
                folder = Path(cfg["output_root"]) / dataset_id / model / f"seed-{seed}"
                status = folder / "status.json"
                if status.exists() and read_json(status)["status"] == "complete":
                    snapshot = read_json(folder / "experiment.json")
                    cache = read_json(Path(cfg["cache_root"]) / dataset_id / "metadata.json")
                    if snapshot["config"] != cfg or snapshot["cache_id"] != cache["cache_id"]:
                        raise ValueError(
                            f"Completed run has different configuration or data: {folder}"
                        )
                    print(f"Already complete: {model}/seed-{seed}", flush=True)
                    completed += 1
                    continue
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        f"{adapter_root.name}.cli",
                        "--config",
                        str(Path(args.config).resolve()),
                        "run",
                        model,
                        "--seed",
                        str(seed),
                        "--device",
                        args.device,
                    ],
                    check=True,
                )
                completed += 1
        result = {
            "completed_or_already_complete": completed,
            "expected": len(selected) * len(cfg["seeds"]),
        }
    elif args.command == "evaluate":
        from .training import evaluate_run

        result = evaluate_run(
            Path(cfg["output_root"]) / dataset_id / args.model / f"seed-{args.seed}", args.device
        )
    else:
        result = summary(cfg)
    print(json.dumps(result, ensure_ascii=False, indent=2))
