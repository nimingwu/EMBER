from __future__ import annotations

import argparse, json
from pathlib import Path
import yaml


def load(path: str) -> dict:
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if cfg.get("schema_version") != 1 or tuple(
        cfg["training"][k] for k in ("epochs", "patience")
    ) != (50, 10):
        raise ValueError("Brennan2019 is fixed to the EEGBench 50 epoch / patience 10 protocol")
    for key in (
        "cache_root",
        "output_root",
        "upstream_root",
        "source_code_root",
        "dataset_root",
        "export_root",
    ):
        cfg[key] = str((path.parent / cfg[key]).resolve())
    cfg["datasets"] = {cfg["dataset_id"]: {"modality": "audio"}}
    return cfg


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/benchmark.yaml")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    sub.add_parser("prepare")
    t = sub.add_parser("targets")
    t.add_argument("--device", default="cuda")
    r = sub.add_parser("run")
    r.add_argument("model")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--device", default="cuda")
    a = p.parse_args()
    cfg = load(a.config)
    if a.command == "plan":
        print(
            json.dumps(
                {
                    "dataset": cfg["dataset_id"],
                    "training": cfg["training"],
                    "n_runs": len(cfg["models"]) * len(cfg["seeds"]),
                },
                indent=2,
            )
        )
    elif a.command == "prepare":
        from .preparation import prepare

        print(json.dumps(prepare(cfg), indent=2))
    elif a.command == "targets":
        from .targets import extract

        print(json.dumps(extract(cfg, a.device), indent=2))
    else:
        from eegbench.training import run

        print(json.dumps(run(cfg, cfg["dataset_id"], a.model, a.seed, a.device), indent=2))


if __name__ == "__main__":
    main()
