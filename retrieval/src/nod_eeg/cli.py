"""Command line entry points for the standalone NOD experiment."""

from __future__ import annotations

import argparse
import json

from .benchmark import check_cache, extract_targets, run, summarize
from .config import load_config, run_directory
from .io import read_json
from .preparation import prepare


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/nod_benchmark.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    sub.add_parser("prepare")
    sub.add_parser("check")
    targets = sub.add_parser("targets")
    targets.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    targets.add_argument("--batch-size", type=int, default=8)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("model")
    run_parser.add_argument("--seed", required=True, type=int)
    run_parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    grid = sub.add_parser("grid")
    grid.add_argument("--model")
    grid.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    sub.add_parser("summarize")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command == "plan":
        runs = [
            {
                "dataset": "nod_eeg",
                "model": model,
                "seed": seed,
                "run_id": str(run_directory(cfg, model, seed)),
            }
            for model in cfg["models"]
            for seed in cfg["seeds"]
        ]
        print(
            json.dumps({"n_runs": len(runs), "training": cfg["training"], "runs": runs}, indent=2)
        )
    elif args.command == "prepare":
        print(json.dumps(prepare(cfg), indent=2))
    elif args.command == "check":
        print(json.dumps(check_cache(cfg), indent=2))
    elif args.command == "targets":
        print(json.dumps(extract_targets(cfg, args.device, args.batch_size), indent=2))
    elif args.command == "run":
        print(json.dumps(run(cfg, args.model, args.seed, args.device), indent=2))
    elif args.command == "grid":
        models = [args.model] if args.model else cfg["models"]
        for model in models:
            if model not in cfg["models"]:
                raise ValueError(f"Model is not configured: {model}")
            for seed in cfg["seeds"]:
                directory = run_directory(cfg, model, seed)
                status = directory / "status.json"
                if status.exists() and read_json(status).get("status") == "complete":
                    print(f"Already complete: {directory}", flush=True)
                    continue
                print(json.dumps(run(cfg, model, seed, args.device), indent=2), flush=True)
    elif args.command == "summarize":
        summarize(cfg)


if __name__ == "__main__":
    main()
