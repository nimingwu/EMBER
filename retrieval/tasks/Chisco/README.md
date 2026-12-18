# Chisco

Use the imagined-speech EEG released by Chisco to retrieve BERT features of the
corresponding Chinese sentences. Read the author-processed 500 Hz epochs of
5.0–8.3 s.

## Data Preparation

The default data directory is `data/Chisco/`, keeping
`derivatives/preprocessed_pkl/` and `derivatives/preprocessed_fif/` from the
release package. The PKL files provide EEG and sentences, while the FIF files
provide channel, coordinate, and timing information; the code aligns the two by
subject and run.

Set the data location in [config.yaml](config.yaml). Paths are relative to the
directory containing the configuration file;
see [ENVIRONMENT.md](../../ENVIRONMENT.md) for installing the shared environment.
The commands below are run from the root of the code package.

## Running

```bash
python main.py Chisco prepare
python main.py Chisco targets --device cuda
python main.py Chisco run eegnet --seed 33 --device cuda
```

Only the imagine phase is used; duplicate release files with byte-identical
content are read only once. Training, validation, and test are split by
normalized sentence at 70%/10%/20%. The target encoder is `bert-base-chinese`.

## Code and Outputs

Data import is in `src/chisco_retrieval/author_preparation.py`, and Chinese target
encoding is in `targets.py`.
Preprocessing caches are written to `cache/Chisco/`, and training outputs to
`outputs/Chisco/`.
The `cache_root` and `output_root` in the configuration can be changed to other
disks.
