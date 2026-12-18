# ZuCo1

Use ZuCo 1.0 sentence-level EEG to retrieve the corresponding GPT-2 text
features. EEG is processed as in GLIM: keep 0.5–10 s sentences, resample from
500 Hz to 128 Hz, pad the 104 real channels to 128 channels, and pad the duration
to 10 s.

## Data Preparation

The default data directory is `data/ZuCo1/`, containing the MATLAB files for the
SR, NR, and TSR tasks listed in the configuration. `channels.json` must provide a
list of electrode names in the same order as the first 104 rows of `rawData`, in
the format `{"channel_names": ["E1", "E2", "..."]}`; replace the ellipsis in the
example with the actual electrode names.

Set the data location in [config.yaml](config.yaml). Paths are relative to the
directory containing the configuration file;
see [ENVIRONMENT.md](../../ENVIRONMENT.md) for installing the shared environment.
The commands below are run from the root of the code package.

## Running

```bash
python main.py ZuCo1 prepare
python main.py ZuCo1 targets --device cuda
python main.py ZuCo1 run eegnet --seed 33 --device cuda
python main.py ZuCo1 grid --device cuda
```

Training, validation, and test are split 70%/10%/20% by unique text, with split
seed 33. Records of the same sentence across different subjects and tasks use the
same split. Each model is run with seeds 33, 34, and 35.

Foundation models receive the real channels after GLIM processing and are then
resampled to the model sampling rate; `model_input_policy: glim` in the
configuration preserves this input scheme. The normalization statistics for text
targets are fitted on training samples.

## Code and Outputs

Sentence reading and preprocessing are in `src/eegbench/preprocessing.py`, target
encoding is in `src/eegbench/targets.py`, and training and retrieval evaluation
are in `training.py` and `evaluation.py` in the same package.
Preprocessing caches are written to `cache/ZuCo1/`, and training outputs to
`outputs/ZuCo1/`.
The `cache_root` and `output_root` in the configuration can be changed to other
disks.
