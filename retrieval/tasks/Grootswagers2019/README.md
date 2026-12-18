# Grootswagers2019

Use the 2019 RSVP EEG to retrieve DINOv2-Giant image features. Data preparation,
training, and evaluation are run separately for the 5 Hz and 20 Hz presentation
conditions. Continuous signals are filtered at 0.1–100 Hz, resampled to 250 Hz,
and epoched to −0.1–1.0 s.

## Data Preparation

The default `data/Grootswagers2019/` uses the ds004018 BIDS release structure: the
BrainVision `.vhdr/.vmrk/.eeg` files under `sub-*/eeg/`, the corresponding event
tables, and the images in `stimuli/`.

Set the data location in [config.yaml](config.yaml). Paths are relative to the
directory containing the configuration file;
see [ENVIRONMENT.md](../../ENVIRONMENT.md) for installing the shared environment.
The commands below are run from the root of the code package.

## Running

```bash
python main.py Grootswagers2019 --condition 5hz prepare
python main.py Grootswagers2019 --condition 5hz targets --device cuda
python main.py Grootswagers2019 --condition 5hz run eegnet --seed 33 --device cuda
python main.py Grootswagers2019 --condition 20hz prepare
python main.py Grootswagers2019 --condition 20hz targets --device cuda
python main.py Grootswagers2019 --condition 20hz run eegnet --seed 33 --device cuda
```

The presentation condition is identified from the event intervals. Target trials
in the task are excluded by default, keeping 200 ordinary image stimuli; the split
is 70%/10%/20% by stimulus, and 11 models and three seeds are run for each
condition separately.

## Code and Outputs

Preprocessing and event matching are in
`src/grootswagers2019_retrieval/preparation.py`. The caches for the two conditions
use `grootswagers2019_5hz` and `grootswagers2019_20hz`, respectively.
Preprocessing caches are written to `cache/Grootswagers2019/`, and training
outputs to `outputs/Grootswagers2019/`.
The `cache_root` and `output_root` in the configuration can be changed to other
disks.
