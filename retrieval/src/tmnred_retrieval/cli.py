from pathlib import Path

from eegbench.single_dataset import main as run_single_dataset

from .preparation import prepare
from .targets import extract


def main():
    run_single_dataset(
        "tmnred_reading_text", Path(__file__).parent, prepare, target_extractor=extract
    )


if __name__ == "__main__":
    main()
