import contextlib
import io
import json
from pathlib import Path

import pytest
import yaml

from eegbench.launch import ROOT, TASKS, main, task_arguments
from eegbench.config import experiments, load_config


@pytest.mark.parametrize("task", TASKS)
def test_every_task_plan_loads_without_data(task):
    args = [task]
    if task == "Grootswagers2019":
        args += ["--condition", "5hz"]
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        main([*args, "plan"])
    result = json.loads(stream.getvalue())
    assert result


@pytest.mark.parametrize("task,dataset", [("THINGS-EEG", "things_eeg"),
                                         ("ZuCo1", "zuco1"), ("ZuCo2", "zuco2")])
def test_task_matrix_contains_only_selected_dataset(task, dataset):
    cfg = load_config(ROOT / "tasks" / task / "config.yaml")
    runs = list(experiments(cfg))
    assert len(runs) == 33
    assert {row["dataset"] for row in runs} == {dataset}
    assert task_arguments(task, ["run", "eegnet", "--seed", "33"])[2:] == [
        "run", dataset, "eegnet", "--seed", "33"]


def test_conditions_have_separate_caches_and_match_dummy():
    from grootswagers2019_retrieval.config import cache_root, load_config
    from eegbench.dummy import load_config as dummy_config
    path = ROOT / "tasks/Grootswagers2019/config.yaml"
    roots = [cache_root(load_config(path, c)) for c in ("5hz", "20hz")]
    dummy = dummy_config(ROOT / "tasks/Dummy/config.yaml")
    assert roots[0] != roots[1]
    for condition, root in zip(("5hz", "20hz"), roots):
        assert Path(dummy["caches"][f"grootswagers2019_{condition}"]) == root


def test_configs_keep_dataset_specific_training():
    def config(task):
        return yaml.safe_load((ROOT / "tasks" / task / "config.yaml").read_text(encoding="utf-8"))
    assert config("ZuCo1")["training"]["model_input_policy"] == "glim"
    assert config("ZuCo2")["training"]["model_input_policy"] == "glim"
    assert config("EMD")["training"]["batch_size"] == 8
    assert config("EEG-Video-Action")["training"]["model_batch_sizes"] == {"labram": 2, "reve": 2}
    assert config("SEED-DV")["training"]["epochs"] == 40
    assert config("SEED-DV")["training"]["patience"] == 5
    assert config("Grootswagers2025")["data"]["bandpass"] is None
