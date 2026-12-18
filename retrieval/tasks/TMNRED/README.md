# TMNRED

Use the reading EEG processed by the TMNRED authors to retrieve BERT features of
the corresponding Chinese sentences. The input is 200 Hz, 30-channel EEGLAB data,
taking the 0–2 s segment after the reading event.

## Data Preparation

The default directory `data/TMNRED/` keeps the BIDS event tables,
`derivatives/preproc/sub-*/ses-*/*.set`, the accompanying `.fdt` (if any), and
`evt.bdf`. The sentence materials are in
`derivatives/source material/source material.xlsx` and cover Block1–Block8.

Set the data location in [config.yaml](config.yaml). Paths are relative to the
directory containing the configuration file;
see [ENVIRONMENT.md](../../ENVIRONMENT.md) for installing the shared environment.
The commands below are run from the root of the code package.

## Running

```bash
python main.py TMNRED prepare
python main.py TMNRED targets --device cuda
python main.py TMNRED run eegnet --seed 33 --device cuda
python main.py TMNRED grid --device cuda
```

Event codes are mapped to the original Block sentence tables by session. The
configuration excludes `sub-24/ses-4`, which lacks a standard `.set` file in the
release package. The authors' existing filtering results are used, and the split
is 70%/10%/20% by unique sentence.

## Code and Outputs

Reading and event matching are in `src/tmnred_retrieval/preparation.py`, and
target encoding is in `targets.py`.
Preprocessing caches are written to `cache/TMNRED/`, and training outputs to
`outputs/TMNRED/`.
The `cache_root` and `output_root` in the configuration can be changed to other
disks.
