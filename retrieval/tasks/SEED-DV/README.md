# SEED-DV

Use SEED-DV's 2-second EEG windows to retrieve V-JEPA 2 video features. Read the
author-released 200 Hz, 0.1–99 Hz EEG, and extract five consecutive windows per
video segment according to the authors' indexing rules.

## Data Preparation

The default data directory must be named `data/SEED-DV/` and contain
`EEG/sub*.npy`, the seven MP4 segments in `Video/`, and
`Video/meta-info/All_video_label.npy`. Expect 21 EEG arrays, each with shape
`(7, 62, 104000)`.

Set the data location in [config.yaml](config.yaml). Paths are relative to the
directory containing the configuration file;
see [ENVIRONMENT.md](../../ENVIRONMENT.md) for installing the shared environment.
The commands below are run from the root of the code package.

## Running

```bash
python main.py SEED-DV prepare-clips
python main.py SEED-DV prepare
python main.py SEED-DV targets --device cuda
python main.py SEED-DV run eegnet --seed 33 --device cuda
```

Video slicing uses NeuralFetch event times; for the seven video segments, the last
slice is shifted back so that it fits within the 2 seconds available at the end of
the file. The NeuralBench splitter is used by video concept; training is
configured for at most 40 epochs with early-stopping patience 5.

## Code and Outputs

Video slicing and EEG indexing are in `src/seed_dv_retrieval/preparation.py`, and
target extraction is in `targets.py`.
Preprocessing caches are written to `cache/SEED-DV/`, and training outputs to
`outputs/SEED-DV/`.
The `cache_root` and `output_root` in the configuration can be changed to other
disks.
