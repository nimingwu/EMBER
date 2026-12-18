from __future__ import annotations
import argparse, json
from pathlib import Path
import yaml


def load(path):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if cfg.get("schema_version") != 1 or tuple(
        cfg["training"][k] for k in ("epochs", "patience")
    ) != (50, 10):
        raise ValueError("Chisco uses fixed 50/10 training")
    if cfg["data"]["phase"] != "imagine":
        raise ValueError("Only the author imagined-speech phase is supported")
    for k in ("cache_root", "output_root", "upstream_root", "dataset_root"):
        cfg[k] = str((path.parent / cfg[k]).resolve())
    cfg["datasets"] = {cfg["dataset_id"]: {"modality": "text"}}
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/benchmark.yaml")
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("plan")
    s.add_parser("prepare")
    t = s.add_parser("targets")
    t.add_argument("--device", default="cuda")
    t.add_argument("--batch-size", type=int, default=16)
    r = s.add_parser("run")
    r.add_argument("model")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--device", default="cuda")
    a = p.parse_args()
    cfg = load(a.config)
    if a.cmd == "plan":
        print(
            json.dumps(
                {
                    "dataset": cfg["dataset_id"],
                    "phase": cfg["data"]["phase"],
                    "training": cfg["training"],
                    "n_runs": len(cfg["models"]) * len(cfg["seeds"]),
                },
                indent=2,
            )
        )
    elif a.cmd == "prepare":
        from .author_preparation import prepare

        print(json.dumps(prepare(cfg), indent=2))
    elif a.cmd == "targets":
        from .targets import extract

        print(json.dumps(extract(cfg, a.device, a.batch_size), indent=2))
    else:
        from eegbench.training import run

        print(json.dumps(run(cfg, cfg["dataset_id"], a.model, a.seed, a.device), indent=2))


if __name__ == "__main__":
    main()
