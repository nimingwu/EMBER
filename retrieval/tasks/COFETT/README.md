# COFETT

Use COFETT inner-speech EEG to retrieve Chinese sentences. Read the interval from
recall onset to rest onset, keep at most 7 seconds, and pad the duration. The
target encoder is `bert-base-chinese`.

## Data Preparation

The default `data/COFETT/` keeps the BIDS `sub-*/ses-*/eeg/*_eeg.edf` files and
the corresponding event tables. The author's stimulus workbooks are placed in
`data/COFETT/author_code/psychopy/`, including `text1-1.xlsx` through
`text1-4.xlsx` and `text2.xlsx`. Electrode coordinates are provided with the code.

Set the data location in [config.yaml](config.yaml). Paths are relative to the
directory containing the configuration file;
see [ENVIRONMENT.md](../../ENVIRONMENT.md) for installing the shared environment.
The commands below are run from the root of the code package.

## Running

```bash
python main.py COFETT preprocess
python main.py COFETT prepare
python main.py COFETT targets --device cuda
python main.py COFETT run eegnet --seed 33 --device cuda
python main.py COFETT grid --device cuda
```

The cleaning steps use MNE, PyPREP, AutoReject, and ICLabel to implement the
automatic processing described in the paper. The manual component inspection in
the paper requires human involvement; what is executed here is the automatic
decision in the code. The cleaned data and trial screening information produced
by `preprocess` are used together by `prepare`.

Sentences are split 70%/10%/20%, and the EEG of repeated sentences belongs to the
same set.

## Code and Outputs

Cleaning, event matching, and target encoding are in
`src/cofett_retrieval/raw_preprocessing.py`, `preparation.py`, and `targets.py`,
respectively.
Preprocessing caches are written to `cache/COFETT/`, and training outputs to
`outputs/COFETT/`.
The `cache_root` and `output_root` in the configuration can be changed to other
disks.
