# ZuCo2

Use ZuCo 2.0 sentence-level EEG to retrieve the corresponding GPT-2 text
features. Read MATLAB v7.3 data and apply GLIM's 0.5–10 s selection, 128 Hz
resampling, 104→128 channel padding, and 10 s duration padding.

## Data Preparation

The default data directory is `data/ZuCo2/`, containing `task1 - NR/Matlab files`
and `task2 - TSR/Matlab files`. `channels.json` has the format
`{"channel_names": [...]}` with 104 real electrode names, whose order must
correspond to the channels of the EEG array. The task directories can be changed
in the configuration.

Set the data location in [config.yaml](config.yaml). Paths are relative to the
directory containing the configuration file;
see [ENVIRONMENT.md](../../ENVIRONMENT.md) for installing the shared environment.
The commands below are run from the root of the code package.

## Running

```bash
python main.py ZuCo2 prepare
python main.py ZuCo2 targets --device cuda
python main.py ZuCo2 run eegnet --seed 33 --device cuda
python main.py ZuCo2 grid --device cuda
```

ZuCo2 is split, trained, and evaluated independently. Unique texts are assigned
to training, validation, and test at 70%/10%/20%, with split seed 33; each model
uses seeds 33, 34, and 35.

`model_input_policy: glim` corresponds to the GLIM EEG input and the subsequent
adaptation to the model sampling rate. Normalization statistics for the GPT-2
target features are fitted on training samples.

## Code and Outputs

Data reading, target encoding, and training are in
`src/eegbench/preprocessing.py`, `targets.py`, and `training.py`, respectively.
Preprocessing caches are written to `cache/ZuCo2/`, and training outputs to
`outputs/ZuCo2/`.
The `cache_root` and `output_root` in the configuration can be changed to other
disks.
