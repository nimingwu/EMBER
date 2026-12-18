# ds005662

Use EEG from a visual-tactile video experiment to retrieve video features.
Continuous EEG is average-referenced and filtered at 0.1–100 Hz, epoched at the
original sampling points to −0.1–0.8 s, baseline-corrected over −0.1–0 s, and
then resampled to 250 Hz.

## Data Preparation

The default `data/ds005662/` keeps the BIDS `sub-*/eeg/*_eeg.bdf` files and event
tables, and the videos are placed under `code/experiment_files/` in the release
package. The event tables must contain `onsetsample`, `istarget`, `stimname`,
`stim`, and `stimdur`.

Set the data location in [config.yaml](config.yaml). Paths are relative to the
directory containing the configuration file;
see [ENVIRONMENT.md](../../ENVIRONMENT.md) for installing the shared environment.
The commands below are run from the root of the code package.

## Running

```bash
python main.py ds005662 prepare
python main.py ds005662 targets --device cuda
python main.py ds005662 run eegnet --seed 33 --device cuda
```

Target trials in the task are excluded by default. The split is 70%/10%/20% by
groups of the same original video and its flipped version, preventing variants of
the same video from entering different sets. Video targets are encoded with
V-JEPA 2.

## Code and Outputs

EEG and video matching are in `src/ds005662_retrieval/preparation.py`, and video
feature extraction is in `targets.py`.
Preprocessing caches are written to `cache/ds005662/`, and training outputs to
`outputs/ds005662/`.
The `cache_root` and `output_root` in the configuration can be changed to other
disks.
