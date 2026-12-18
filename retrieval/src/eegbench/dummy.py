"""Fit NeuralBench's constant target predictor from a prepared retrieval cache."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from .io import read_json, read_rows


def load_config(path):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("upstream_root", "output_root"):
        cfg[key] = str((path.parent / cfg[key]).resolve())
    cfg["caches"] = {
        name: str((path.parent / value).resolve()) for name, value in cfg["caches"].items()
    }
    return cfg


from .target_scaling import fit_target_scaler


def evaluate(cache):
    import torch
    from neuralbench.baselines import DummyPredictor
    from .evaluation import full_retrieval
    from .splits import validate_splits

    cache = Path(cache)
    metadata = read_json(cache / "metadata.json")
    samples = read_rows(cache / "samples.jsonl")
    validate_splits(samples, metadata.get("split_policy", "stimulus_disjoint"))
    target_root = (cache / metadata.get("target_cache_relative", ".")).resolve()
    meta = read_json(target_root / "embeddings.json")
    embeddings = np.load(target_root / "embeddings.npy", mmap_mode="r", allow_pickle=False)
    indices = {str(uid): i for i, uid in enumerate(meta["target_ids"])}
    if len(indices) != len(embeddings) or len(indices) != len(meta["target_ids"]):
        raise ValueError("Target identifiers must uniquely index the embedding array")
    train = [row for row in samples if row["split"] == "train"]
    validation = [row for row in samples if row["split"] == "val"]
    test = [row for row in samples if row["split"] == "test"]
    if not train or not validation or not test:
        raise ValueError("The cache must contain train, val and test samples")
    fit = train + validation
    fit_targets = torch.from_numpy(
        np.array(embeddings[[indices[str(row["target_id"])] for row in fit]], dtype=np.float32)
    )
    test_targets = torch.from_numpy(
        np.array(embeddings[[indices[str(row["target_id"])] for row in test]], dtype=np.float32)
    )
    scaled = metadata["modality"] in {"text", "audio"}
    if scaled:
        scaler = fit_target_scaler(embeddings, indices, train)
        fit_targets = scaler.transform(fit_targets)
        test_targets = scaler.transform(test_targets)
    model = DummyPredictor(mode="auto", random_state=33).build(load_targets=lambda: fit_targets)
    with torch.inference_mode():
        predictions = model(torch.zeros((len(test), 1), dtype=torch.float32))
    return {
        "dataset": metadata["dataset"],
        "model": "dummy",
        "fit_rows": len(fit),
        "test_rows": len(test),
        "fit_target_space": "standardized" if scaled else "raw",
        **full_retrieval(predictions, test_targets, test),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    run = sub.add_parser("run")
    run.add_argument("dataset", help="Cache name from config.yaml, or all")
    run.add_argument("--cache", type=Path, help="Override the prepared cache for one dataset")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command == "plan":
        print(json.dumps(cfg["caches"], ensure_ascii=False, indent=2))
        return
    if args.dataset != "all" and args.dataset not in cfg["caches"]:
        parser.error(f"Unknown dataset {args.dataset}; choose {', '.join(cfg['caches'])}")
    if args.cache and args.dataset == "all":
        parser.error("--cache applies to one dataset")
    from .upstream import verify_runtime

    verify_runtime(Path(cfg["upstream_root"]))
    output = Path(cfg["output_root"])
    output.mkdir(parents=True, exist_ok=True)
    names = cfg["caches"] if args.dataset == "all" else [args.dataset]
    for name in names:
        result = evaluate(args.cache or Path(cfg["caches"][name]))
        text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        (output / f"{name}.json").write_text(text + "\n", encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
