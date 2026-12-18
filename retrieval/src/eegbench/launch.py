"""Select a dataset task and call its preparation or retrieval entry point."""

import argparse
import importlib
from pathlib import Path
import sys

TASKS = {
    "THINGS-EEG": ("eegbench.cli", "things_eeg"),
    "ZuCo1": ("eegbench.cli", "zuco1"),
    "ZuCo2": ("eegbench.cli", "zuco2"),
    "Brennan2019": ("brennan2019_retrieval.cli", None),
    "Chisco": ("chisco_retrieval.cli", None),
    "COFETT": ("cofett_retrieval.cli", None),
    "ds005662": ("ds005662_retrieval.cli", None),
    "EEG-Video-Action": ("eeg_video_action.cli", None),
    "EMD": ("emd_retrieval.cli", None),
    "Grootswagers2019": ("grootswagers2019_retrieval.cli", None),
    "Grootswagers2025": ("grootswagers2025_retrieval.cli", None),
    "NOD_EEG": ("nod_eeg.cli", None),
    "SEED-DV": ("seed_dv_retrieval.cli", None),
    "TMNRED": ("tmnred_retrieval.cli", None),
    "Dummy": ("eegbench.dummy", None),
}
ROOT = Path(__file__).resolve().parents[2]


def task_arguments(task, args):
    args = list(args)
    config = ROOT / "tasks" / task / "config.yaml"
    if "--config" in args:
        index = args.index("--config")
        if index + 1 == len(args):
            raise ValueError("--config requires a YAML file")
        config = Path(args[index + 1]).resolve()
        del args[index : index + 2]
    dataset = TASKS[task][1]
    if dataset and args:
        if args[0] in {"prepare", "targets", "run", "check"}:
            args.insert(1, dataset)
        elif args[0] == "grid":
            args.extend(["--dataset", dataset])
    return ["--config", str(config), *args]


def main(argv=None):
    parser = argparse.ArgumentParser(description="EEGBench EEG retrieval tasks")
    parser.add_argument("task", choices=[*TASKS])
    parser.add_argument(
        "arguments", nargs=argparse.REMAINDER, help="Task options and command; use TASK --help"
    )
    args = parser.parse_args(argv)
    module = importlib.import_module(TASKS[args.task][0])
    previous = sys.argv
    try:
        sys.argv = [args.task, *task_arguments(args.task, args.arguments)]
        module.main()
    finally:
        sys.argv = previous


if __name__ == "__main__":
    main()
