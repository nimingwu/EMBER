# THINGS-EEG

Use THINGS-EEG2 to retrieve DINOv2-Giant image features. Classical models use
ATM's epoching and MVNN processing; Foundation models perform their own input
processing from the raw recordings while keeping the same trials and data split.

## Data Preparation

By default, `Raw_EEG_data/` and `Image_set/` are placed under `data/THINGS-EEG/`.
The former contains `raw_eeg_training.npy` and `raw_eeg_test.npy` for 10 subjects
with 4 sessions each; the latter contains `image_metadata.npy`,
`training_images/`, and `test_images/`.

`prepare_layout.py` generates the stimulus table from the released image index and
creates the `Raw_data/` directory links for ATM. It supports the original download
structure in which the subject directory is nested one extra level.

Set the data location in [config.yaml](config.yaml). Paths are relative to the
directory containing the configuration file;
see [ENVIRONMENT.md](../../ENVIRONMENT.md) for installing the shared environment.
The commands below are run from the root of the code package.

## Running

```bash
python tasks/THINGS-EEG/prepare_layout.py
python main.py THINGS-EEG prepare
python main.py THINGS-EEG prepare-image-foundation
python main.py THINGS-EEG targets --device cuda
python main.py THINGS-EEG run eegnet --seed 33 --device cuda
python main.py THINGS-EEG grid --device cuda
```

The training/test partition provided by the dataset is kept, and the validation
set is split by NeuralBench subject–session records. MVNN is fitted per subject
and session using the official training partition. At test time, single-trial EEG
is predicted first, and predictions are then aggregated by subject and image.

## Code and Outputs

The ATM interface is in `src/eegbench/preprocessing.py`, and Foundation input
preparation is in `image_foundation.py`. The three Foundation caches share the
image targets from the base cache.
Preprocessing caches are written to `cache/THINGS-EEG/`, and training outputs to
`outputs/THINGS-EEG/`.
The `cache_root` and `output_root` in the configuration can be changed to other
disks.
