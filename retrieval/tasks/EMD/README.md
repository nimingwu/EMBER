# EMD

Use EMD's multimodal natural-video EEG to retrieve V-JEPA 2 video features. Read
the author-released 500 Hz, 127-channel EEG and use the 0–3 s window after
stimulus onset.

## Data Preparation

The default `data/EMD/` follows the ds008257 release structure. EEG is in
`EMD/eeg/`, and videos are in `stimulus_set/stimulus_set/stimuli/`, the latter
containing `train/` and `test/`. Keep the metadata files next to the EEG arrays so
that they can be matched to subject, session, and video ID.

Set the data location in [config.yaml](config.yaml). Paths are relative to the
directory containing the configuration file;
see [ENVIRONMENT.md](../../ENVIRONMENT.md) for installing the shared environment.
The commands below are run from the root of the code package.

## Running

```bash
python main.py EMD prepare
python main.py EMD targets --device cuda
python main.py EMD run eegnet --seed 33 --device cuda
```

Use the released 1,000 training videos and 102 test videos, holding out 20% of the
training videos for validation. Videos are sampled at 4 Hz to form 64-frame
inputs, and 1,408-dimensional features are extracted. The default batch size is 8.

## Code and Outputs

Reading and sample matching are in `src/emd_retrieval/preparation.py`, and video
features are in `targets.py`. The electrode coordinate file is distributed with
the code in `resources/`.
Preprocessing caches are written to `cache/EMD/`, and training outputs to
`outputs/EMD/`.
The `cache_root` and `output_root` in the configuration can be changed to other
disks.
