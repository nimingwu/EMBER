from pathlib import Path

from eegbench.single_dataset import main as run_single_dataset

from .preparation import prepare
from .raw_preprocessing import preprocess
from .targets import extract


def main():
    run_single_dataset(
        "cofett_inner_speech_text",
        Path(__file__).parent,
        prepare,
        preprocess=preprocess,
        target_extractor=extract,
    )


if __name__ == "__main__":
    main()
