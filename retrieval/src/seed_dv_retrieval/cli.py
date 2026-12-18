"""Minimal commands for SEED-DV video retrieval with the shared runner."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import yaml
from eegbench.config import CLASSIC_MODELS, FOUNDATION_MODELS

DATASET_ID = "seed_dv"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "benchmark.yaml"


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if cfg.get("schema_version") != 1 or cfg.get("dataset_id") != DATASET_ID:
        raise ValueError("Expected schema_version=1, dataset_id=seed_dv")
    if not cfg.get("models") or set(cfg["models"]) - set(CLASSIC_MODELS + FOUNDATION_MODELS):
        raise ValueError("Models must come from the 11 configured NeuralBench models")
    if not cfg.get("seeds") or len(set(cfg["seeds"])) != len(cfg["seeds"]):
        raise ValueError("Seeds must be nonempty and unique")
    for key in ("dataset_root", "cache_root", "output_root", "upstream_root"):
        cfg[key] = str((path.parent / cfg[key]).resolve())
    cfg["author_code_commit"] = "18af805753bc89e796625cdaaca1d0844bee22a8"
    cfg["datasets"] = {DATASET_ID: {"modality": "video"}}
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "inspect", "prepare-clips", "prepare", "check", "summary"):
        commands.add_parser(command)
    target = commands.add_parser("targets")
    target.add_argument("--device", default="cuda")
    worker = commands.add_parser("targets-worker")
    worker.add_argument("--index", required=True, type=int)
    worker.add_argument("--workers", required=True, type=int)
    worker.add_argument("--device", default="cuda")
    merge = commands.add_parser("targets-merge")
    merge.add_argument("--workers", required=True, type=int)
    run = commands.add_parser("run")
    run.add_argument("model")
    run.add_argument("--seed", type=int, required=True)
    run.add_argument("--device", default="cuda")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("model")
    evaluate.add_argument("--seed", type=int, required=True)
    evaluate.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command == "plan":
        result = {
            "dataset": DATASET_ID,
            "models": cfg["models"],
            "seeds": cfg["seeds"],
            "runs": len(cfg["models"]) * len(cfg["seeds"]),
            "dataset_root": cfg["dataset_root"],
        }
    elif args.command == "inspect":
        from .preparation import inspect

        result = inspect(cfg)
    elif args.command == "prepare-clips":
        from .preparation import prepare_clips

        result = prepare_clips(cfg)
    elif args.command == "prepare":
        from .preparation import prepare

        result = prepare(cfg)
    elif args.command == "targets":
        from .targets import extract

        result = extract(cfg, args.device)
    elif args.command == "targets-worker":
        from .targets import extract_partition

        result = extract_partition(cfg, args.index, args.workers, args.device)
    elif args.command == "targets-merge":
        from .targets import merge_partitions

        result = merge_partitions(cfg, args.workers)
    elif args.command == "check":
        from eegbench.reporting import check_cache

        result = check_cache(cfg, DATASET_ID)
    elif args.command == "summary":
        from eegbench.single_dataset import summary

        result = summary(cfg)
    elif args.command == "run":
        from eegbench.training import run

        result = run(cfg, DATASET_ID, args.model, args.seed, args.device)
    else:
        from eegbench.training import evaluate_run

        result = evaluate_run(
            Path(cfg["output_root"]) / DATASET_ID / args.model / f"seed-{args.seed}", args.device
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
