from __future__ import annotations
import argparse, json
from pathlib import Path
import yaml


def load(path: str) -> dict:
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if cfg.get("schema_version") != 1 or tuple(
        cfg["training"][x] for x in ("epochs", "patience")
    ) != (50, 10):
        raise ValueError("ds005662 uses fixed 50/10 training")
    for key in ("cache_root", "output_root", "upstream_root", "dataset_root"):
        cfg[key] = str((path.parent / cfg[key]).resolve())
    cfg["datasets"] = {cfg["dataset_id"]: {"modality": "video"}}
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/benchmark.yaml")
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("plan")
    s.add_parser("prepare")
    t = s.add_parser("targets")
    t.add_argument("--device", default="cuda")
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
                    "training": cfg["training"],
                    "n_runs": len(cfg["models"]) * len(cfg["seeds"]),
                },
                indent=2,
            )
        )
    elif a.cmd == "prepare":
        from .preparation import prepare

        print(json.dumps(prepare(cfg), indent=2))
    elif a.cmd == "targets":
        from .targets import extract

        print(json.dumps(extract(cfg, a.device), indent=2))
    else:
        from eegbench.training import run

        print(json.dumps(run(cfg, cfg["dataset_id"], a.model, a.seed, a.device), indent=2))


if __name__ == "__main__":
    main()
