"""Create ATM's input layout and stimulus index from the released THINGS files."""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from eegbench.config import load_config


def prepare_layout(cfg):
    ds = cfg["datasets"]["things_eeg"]
    raw_root, image_root = Path(ds["raw_root"]), Path(ds["image_root"])
    layout = Path(ds["root"])
    for subject in ds["subjects"]:
        candidates = [raw_root / subject / subject, raw_root / subject]
        source = next((p for p in candidates if (p / "ses-01/raw_eeg_training.npy").is_file()), None)
        if source is None:
            raise FileNotFoundError(f"No raw THINGS recording for {subject} under {raw_root}")
        for session in range(1, ds["sessions"] + 1):
            for partition in ("training", "test"):
                path = source / f"ses-{session:02d}" / f"raw_eeg_{partition}.npy"
                if not path.is_file():
                    raise FileNotFoundError(path)
        link = layout / "Raw_data" / subject
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists() and not link.is_symlink():
            link.symlink_to(source, target_is_directory=True)
        if link.resolve() != source.resolve():
            raise ValueError(f"Input link points elsewhere: {link}")
    metadata = np.load(image_root / "image_metadata.npy", allow_pickle=True).item()
    rows = []
    for partition, prefix in (("training", "train"), ("test", "test")):
        folder = image_root / f"{partition}_images"
        if (folder / folder.name).is_dir():
            folder = folder / folder.name
        files, concepts = metadata[prefix + "_img_files"], metadata[prefix + "_img_concepts"]
        for i, (filename, concept) in enumerate(zip(files, concepts, strict=True), 1):
            path = folder / str(concept) / str(filename)
            if not path.is_file():
                raise FileNotFoundError(path)
            rows.append({"partition": partition, "condition_id": i,
                         "image": path.relative_to(image_root).as_posix(), "concept": str(concept)})
    table = Path(ds["stimulus_csv"])
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["partition", "condition_id", "image", "concept"])
        writer.writeheader()
        writer.writerows(rows)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    args = parser.parse_args()
    print(prepare_layout(load_config(args.config)))
