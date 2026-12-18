from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from eegbench.io import read_json, write_json
from eegbench.preprocessing import CacheWriter
from eegbench.reporting import METRIC, check_cache, summarize


def test_cache_writer_reader_and_shape_check(tmp_path):
    from eegbench.data import RetrievalDataset

    root = tmp_path / "sample"
    writer = CacheWriter(root, shard_size=2)
    for i, phase in enumerate(["train", "val", "test"]):
        writer.add(
            np.full((2, 8), i, dtype=np.float32),
            {
                "sample_id": str(i),
                "target_id": str(i),
                "subject": "s1",
                "split": phase,
                "valid_length": 8,
            },
        )
    writer.finish(
        {
            "dataset": "sample",
            "modality": "text",
            "frequency": 128,
            "valid_channels": 2,
            "channel_names": ["a", "b"],
            "channel_positions": [[0, 0, 0], [1, 1, 1]],
        },
        {str(i): {"text": str(i)} for i in range(3)},
        {},
    )
    metadata = read_json(root / "metadata.json")
    write_json(
        root / "embeddings.json",
        {
            "dataset_cache_id": metadata["cache_id"],
            "target_ids": ["0", "1", "2"],
            "shape": [3, 4],
        },
    )
    np.save(root / "embeddings.npy", np.ones((3, 4), dtype=np.float32))
    dataset = RetrievalDataset(root, "train", "eegnet")
    assert len(dataset) == 1
    assert dataset[0][1]["target_id"] == "0"
    assert check_cache({"cache_root": str(tmp_path)}, "sample")["dataset"] == "sample"
    assert not (root / "preparation_report.json").exists()
    np.save(root / "eeg-00001.npy", np.ones((1, 2, 7), dtype=np.float32))
    with pytest.raises(ValueError, match="Invalid EEG array"):
        check_cache({"cache_root": str(tmp_path)}, "sample")


def test_run_evaluation_and_summary_use_saved_configuration(tmp_path, monkeypatch):
    import lightning.pytorch as pl
    from eegbench import training
    from eegbench.single_dataset import summary

    cfg = {
        "upstream_root": str(tmp_path),
        "output_root": str(tmp_path / "outputs"),
        "models": ["eegnet"],
        "seeds": [33],
        "dataset_id": "sample",
        "datasets": {"sample": {}},
        "training": {
            "monitor": "val/score",
            "epochs": 1,
            "patience": 1,
            "precision": "32-true",
            "gradient_clip": 1,
        },
    }
    loader = SimpleNamespace(
        dataset=SimpleNamespace(
            metadata={"cache_id": "synthetic-cache"}, frequency=128, channel_names=["a", "b"]
        )
    )
    monkeypatch.setattr(training, "verify_runtime", lambda root: None)
    monkeypatch.setattr(
        training, "make_loaders", lambda *args: dict.fromkeys(["train", "val", "test"], loader)
    )
    monkeypatch.setattr(training, "resolve_model", lambda *a, **kw: {"name": "eegnet"})
    monkeypatch.setattr(
        training, "build_module", lambda *a, **kw: (torch.nn.Linear(2, 2), None, {})
    )
    monkeypatch.setattr(training, "predict", lambda *a: (torch.ones(1, 2), torch.ones(1, 2), []))
    monkeypatch.setattr(training, "full_retrieval", lambda *a: {METRIC: 0.5})

    class Trainer:
        def __init__(self, **kwargs):
            self.checkpoint = kwargs["callbacks"][0]

        def fit(self, module, **kwargs):
            path = Path(self.checkpoint.dirpath) / "best.ckpt"
            path.parent.mkdir(parents=True)
            torch.save({"state_dict": module.state_dict(), "epoch": 0}, path)
            self.checkpoint.best_model_path = str(path)
            self.checkpoint.best_model_score = torch.tensor(0.5)

    monkeypatch.setattr(pl, "Trainer", Trainer)
    result = training.run(cfg, "sample", "eegnet", 33, device="cpu")
    run_dir = Path(cfg["output_root"]) / "sample/eegnet/seed-33"
    assert result[METRIC] == 0.5
    assert training.evaluate_run(run_dir, device="cpu")[METRIC] == 0.5
    summarize(cfg)
    assert summary(cfg)["complete"] == 1
    assert (Path(cfg["output_root"]) / "per_seed.csv").exists()
    assert not (run_dir / "environment.json").exists()
    assert not (Path(cfg["output_root"]) / "coverage.json").exists()


def test_text_ids_keep_existing_split_order():
    import hashlib
    import json
    from eegbench.splits import canonical_text, text_id

    for text in ["Alice reads a book.", "café au lait", "  a\t b\n"]:
        old_id = hashlib.sha256(
            json.dumps(canonical_text(text), sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        assert text_id(text) == old_id


@pytest.mark.parametrize('bad_indices', [False, True])
def test_video_partition_merge_keeps_index_validation(tmp_path, bad_indices):
    from seed_dv_retrieval.targets import merge_partitions

    root = tmp_path / 'seed_dv'
    parts = root / 'target_parts'
    parts.mkdir(parents=True)
    write_json(root / 'metadata.json', {'cache_id': 'synthetic'})
    write_json(root / 'targets.json', {str(i): {} for i in range(3)})
    for worker in range(2):
        indices = np.arange(worker, 3, 2)
        if bad_indices and worker == 1:
            indices = np.array([0])
        np.savez(parts / f'part-{worker}.npz', indices=indices,
                 values=np.full((len(indices), 1408), worker, dtype=np.float32))
        write_json(parts / f'part-{worker}.json', {
            'index': worker, 'workers': 2, 'dataset_cache_id': 'synthetic',
            'extractor': {}, 'model_commit': None,
        })
    cfg = {'cache_root': str(tmp_path), 'dataset_id': 'seed_dv'}
    if bad_indices:
        with pytest.raises(ValueError, match='wrong indices or shape'):
            merge_partitions(cfg, 2)
    else:
        assert merge_partitions(cfg, 2)['targets'] == 3
        np.testing.assert_array_equal(np.load(root / 'embeddings.npy')[:, 0], [0, 1, 0])
