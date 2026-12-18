"""Machine-independent entry points. GPU device selection uses CUDA_VISIBLE_DEVICES."""

from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path
from .config import DATASETS, eeg_cache_path, experiments, load_config
from .io import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/benchmark.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan", help="Print the complete independent experiment matrix")
    prep = sub.add_parser("prepare", help="Prepare EEG and fixed per-dataset splits")
    prep.add_argument("dataset", choices=DATASETS)
    sub.add_parser(
        "prepare-image-foundation", help="Prepare official Foundation inputs after ATM cache"
    )
    embed = sub.add_parser("targets", help="Extract frozen NeuralBench target embeddings")
    embed.add_argument("dataset", choices=DATASETS)
    embed.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    embed.add_argument("--batch-size", type=int, default=8)
    run = sub.add_parser("run", help="Train and evaluate exactly one experiment")
    run.add_argument("dataset", choices=DATASETS)
    run.add_argument("model")
    run.add_argument("--seed", type=int, required=True)
    run.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    run.add_argument("--resume-checkpoint", type=Path)
    grid = sub.add_parser(
        "grid", help="Sequential fresh-process execution; skip only completed runs"
    )
    grid.add_argument("--dataset", choices=DATASETS)
    grid.add_argument("--model")
    grid.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    evaluate = sub.add_parser("evaluate", help="Reload weights and recompute full retrieval")
    evaluate.add_argument("run_dir", type=Path)
    evaluate.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    sub.add_parser("summarize", help="Export per-seed and per-dataset model tables")
    check = sub.add_parser("check", help="Check EEG array shapes and dataset splits")
    check.add_argument("dataset", choices=DATASETS)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command == "plan":
        runs = list(experiments(cfg))
        print(json.dumps({"n_runs": len(runs), "runs": runs}, indent=2))
    elif args.command == "prepare":
        from .preprocessing import prepare

        prepare(cfg, args.dataset)
    elif args.command == "prepare-image-foundation":
        from .image_foundation import prepare_foundation_images

        prepare_foundation_images(cfg)
    elif args.command == "targets":
        from .targets import extract_targets

        extract_targets(cfg, args.dataset, args.device, args.batch_size)
    elif args.command == "run":
        from .training import run

        print(
            json.dumps(
                run(
                    cfg,
                    args.dataset,
                    args.model,
                    args.seed,
                    args.device,
                    resume_checkpoint=args.resume_checkpoint,
                ),
                indent=2,
            )
        )
    elif args.command == "grid":
        for item in experiments(cfg, args.dataset, args.model):
            directory = Path(cfg["output_root"]) / item["run_id"]
            status = directory / "status.json"
            if status.exists() and read_json(status)["status"] == "complete":
                snapshot = read_json(directory / "experiment.json")
                if snapshot["config"] != cfg:
                    raise ValueError(f"Completed run has different code/config: {directory}")
                cache_meta = read_json(
                    eeg_cache_path(cfg, item["dataset"], item["model"]) / "metadata.json"
                )
                if cache_meta["cache_id"] != snapshot["cache_id"]:
                    raise ValueError(f"Completed run has a different data cache: {directory}")
                print(f"Already complete: {item['run_id']}", flush=True)
                continue
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "eegbench",
                    "--config",
                    str(Path(args.config).resolve()),
                    "run",
                    item["dataset"],
                    item["model"],
                    "--seed",
                    str(item["seed"]),
                    "--device",
                    args.device,
                ],
                check=True,
            )
    elif args.command == "evaluate":
        from .training import evaluate_run

        print(json.dumps(evaluate_run(args.run_dir, args.device), indent=2))
    elif args.command == "summarize":
        from .reporting import summarize

        summarize(cfg)
    elif args.command == "check":
        from .reporting import check_cache

        print(json.dumps(check_cache(cfg, args.dataset), indent=2))


if __name__ == "__main__":
    main()
