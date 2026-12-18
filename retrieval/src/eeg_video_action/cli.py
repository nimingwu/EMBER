"""Prepare Single-shot EEG, extract aligned video targets, and run NeuralBench."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/benchmark.yaml")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    commands.add_parser("prepare")
    targets = commands.add_parser("targets")
    targets.add_argument("--device", default="cuda")
    run = commands.add_parser("run")
    run.add_argument("model")
    run.add_argument("--seed", required=True, type=int)
    run.add_argument("--device", default="cuda")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("run_dir", type=Path)
    evaluate.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cfg = load(args.config)
    if args.command == "plan":
        result = {
            "dataset": cfg["dataset_id"],
            "data": cfg["data"],
            "models": cfg["models"],
            "seeds": cfg["seeds"],
            "runs": len(cfg["models"]) * len(cfg["seeds"]),
        }
    elif args.command == "prepare":
        from .preparation import prepare

        result = prepare(cfg)
    elif args.command == "targets":
        from .targets import extract

        result = extract(cfg, args.device)
    elif args.command == "run":
        from eegbench.training import run as train

        result = train(cfg, cfg["dataset_id"], args.model, args.seed, args.device)
    else:
        from eegbench.training import evaluate_run

        result = evaluate_run(args.run_dir, args.device)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
