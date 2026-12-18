# Grootswagers2025

Read the author-released infant RSVP CoSMoMVPA epochs and retrieve DINOv2-Giant
image features. Use the authors' cleaned data low-pass filtered at 40 Hz, keeping
the −0.1–0.8 s window.

## Data Preparation

The default directory `data/Grootswagers2025/` uses the ds005106 release package.
It requires the 42 exports in
`derivatives/cosmomvpa/sub-*_cosmomvpa_clean_rawdata.mat` and
`code/experiment/stimuli/stimXXX_*.png`.

Set the data location in [config.yaml](config.yaml). Paths are relative to the
directory containing the configuration file;
see [ENVIRONMENT.md](../../ENVIRONMENT.md) for installing the shared environment.
The commands below are run from the root of the code package.

## Running

```bash
python main.py Grootswagers2025 prepare
python main.py Grootswagers2025 targets --device cuda
python main.py Grootswagers2025 run eegnet --seed 33 --device cuda
```

The author channels are mapped to a fixed 32-channel order, missing channels are
zero-filled, and microvolts are converted to volts. The split into training,
validation, and test is by 200 image stimuli, at a ratio of 70%/10%/20%.

## Code and Outputs

Reading and mapping of the released data are in
`src/grootswagers2025_retrieval/author_cosmo_cache.py`, and target encoding is in
`targets.py`.
Preprocessing caches are written to `cache/Grootswagers2025/`, and training
outputs to `outputs/Grootswagers2025/`.
The `cache_root` and `output_root` in the configuration can be changed to other
disks.
