# NOD_EEG

Use NOD-EEG to retrieve DINOv2-Giant image features. Take the released cleaned
continuous EEG as input and apply 0.1–100 Hz filtering, −0.1–0.8 s epoching, and
−0.1–0 s baseline correction.

## Data Preparation

The default directory `data/NOD_EEG/` contains the `*_eeg_clean.fif` files under
`derivatives/preprocessed/raw/`, `derivatives/detailed_events/sub-XX_events.csv`,
and `stimuli/ImageNet/*.JPEG`. The detailed event tables provide the mapping
between images and ImageNet classes.

Set the data location in [config.yaml](config.yaml). Paths are relative to the
directory containing the configuration file;
see [ENVIRONMENT.md](../../ENVIRONMENT.md) for installing the shared environment.
The commands below are run from the root of the code package.

## Running

```bash
python main.py NOD_EEG prepare
python main.py NOD_EEG targets --device cuda
python main.py NOD_EEG run eegnet --seed 33 --device cuda
python main.py NOD_EEG grid --device cuda
```

Training, validation, and test are split by ImageNet `class_id` at a ratio of
70%/10%/20%. Each model uses three independent seeds. NOD's training entry point
is kept inside the dataset package and calls NeuralBench models, losses, and
retrieval metrics.

## Code and Outputs

Data preparation is in `src/nod_eeg/preparation.py`, and target extraction,
training, and evaluation are in `src/nod_eeg/benchmark.py`.
Preprocessing caches are written to `cache/NOD_EEG/`, and training outputs to
`outputs/NOD_EEG/`.
The `cache_root` and `output_root` in the configuration can be changed to other
disks.
