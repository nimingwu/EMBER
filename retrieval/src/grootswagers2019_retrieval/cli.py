"""CLI for the independently evaluated 5 Hz and 20 Hz RSVP datasets."""

from __future__ import annotations

import argparse
import json

from eegbench.io import read_json

from .config import cache_root, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/benchmark.yaml")
    parser.add_argument("--condition", choices=("5hz", "20hz"), required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    commands.add_parser("inspect")
    commands.add_parser("prepare")
    targets = commands.add_parser("targets")
    targets.add_argument("--device", default="cuda")
    targets.add_argument("--batch-size", type=int, default=8)
    commands.add_parser("check")
    run_command = commands.add_parser("run")
    run_command.add_argument("model")
    run_command.add_argument("--seed", required=True, type=int)
    run_command.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cfg = load_config(args.config, args.condition)
    if args.command == "plan":
        print(
            json.dumps(
                {
                    "dataset": cfg["dataset_id"],
                    "condition": args.condition,
                    "runs": len(cfg["models"]) * len(cfg["seeds"]),
                    "training": cfg["training"],
                },
                indent=2,
            )
        )
    elif args.command == "prepare":
        from .preparation import prepare

        print(json.dumps(prepare(cfg), indent=2))
    elif args.command == "inspect":
        from .preparation import inspect

        print(json.dumps(inspect(cfg), indent=2))
    elif args.command == "targets":
        from .targets import extract

        print(json.dumps(extract(cfg, args.device, args.batch_size), indent=2))
    elif args.command == "check":
        root = cache_root(cfg)
        metadata = read_json(root / "metadata.json")
        print(
            json.dumps(
                {
                    "cache": str(root),
                    "cache_id": metadata["cache_id"],
                    "targets": len(read_json(root / "targets.json")),
                    "embeddings": (root / "embeddings.json").is_file(),
                },
                indent=2,
            )
        )
    else:
        from eegbench.training import run

        print(json.dumps(run(cfg, cfg["dataset_id"], args.model, args.seed, args.device), indent=2))


if __name__ == "__main__":
    main()
