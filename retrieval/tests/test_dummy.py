import json

import numpy as np
import pytest
import torch

from eegbench.dummy import evaluate
from eegbench.target_scaling import fit_target_scaler


def make_cache(tmp_path, modality):
    values = np.random.default_rng(33).normal(size=(18, 7)).astype(np.float32)
    values *= np.array([1, 10, .01, 4, 30, .3, 2], dtype=np.float32)
    rows = []

    for phase, ids in [("train", [0, 0, 0, 1, 2, 3]), ("val", [4, 5]),
                       ("test", list(range(6, 18)) * 2)]:
        for i, uid in enumerate(ids):
            rows.append({"sample_id": f"{phase}/{i}", "subject": f"s{i // 12}",
                         "target_id": str(uid), "split": phase})
    (tmp_path / "metadata.json").write_text(json.dumps({"dataset": "synthetic", "modality": modality}))
    (tmp_path / "samples.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    (tmp_path / "embeddings.json").write_text(json.dumps({"target_ids": [str(i) for i in range(18)]}))
    np.save(tmp_path / "embeddings.npy", values)
    return values, rows


@pytest.mark.parametrize("modality", ["text", "audio", "image", "video"])
def test_dummy_matches_constant_mean_in_the_evaluation_space(tmp_path, modality):
    from neuraltrain.utils import StandardScaler
    from eegbench.evaluation import full_retrieval
    values, rows = make_cache(tmp_path, modality)
    train = torch.from_numpy(values[[0, 0, 0, 1, 2, 3]])
    fit = torch.from_numpy(values[[0, 0, 0, 1, 2, 3, 4, 5]])
    test = torch.from_numpy(values[list(range(6, 18)) * 2])
    if modality in ("text", "audio"):
        scale = StandardScaler(dim=1).fit(train)
        fit, test = scale.transform(fit), scale.transform(test)
    predicted = fit.mean(0, keepdim=True).repeat(len(test), 1)
    expected = full_retrieval(predicted, test, [r for r in rows if r["split"] == "test"])
    actual = evaluate(tmp_path)
    assert actual["fit_rows"] == 8
    assert actual["n_candidates"] == 12
    assert actual["n_subject_target_queries"] == 24
    for key, value in expected.items():
        assert actual[key] == pytest.approx(value)


def test_scaler_uses_training_sample_weights(tmp_path):
    values, rows = make_cache(tmp_path, "text")
    train = [r for r in rows if r["split"] == "train"]
    scaler = fit_target_scaler(values, {str(i): i for i in range(len(values))}, train)
    selected = torch.from_numpy(values[[0, 0, 0, 1, 2, 3]])
    torch.testing.assert_close(scaler._mean, selected.mean(0))
    torch.testing.assert_close(scaler._var, selected.var(0))
    assert scaler._n_samples_seen == 6


def test_dummy_rejects_cross_split_target_reuse(tmp_path):
    _, rows = make_cache(tmp_path, "text")
    rows[-1]["target_id"] = "0"
    (tmp_path / "samples.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(ValueError, match="leakage"):
        evaluate(tmp_path)
