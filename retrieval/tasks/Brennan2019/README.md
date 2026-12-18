# Brennan2019

Align word-locked EEG during natural speech listening with Wav2Vec2 audio
features. The EEG keeps the authors' re-referencing, bad-channel repair, ICA, and
trial rejection, using a −0.3–1.0 s window; the final low-pass cutoff is 100 Hz,
with a 0.1 Hz high-pass and no baseline correction retained.

## Data Preparation

The default `data/Brennan2019/` contains the raw FieldTrip `Sxx.mat` files, the
authors' processing parameters in `proc/Sxx.mat`, and
`audio/DownTheRabbitHoleFinal_SoundFile*.wav`. First run `preprocess.m` in this
directory to generate the `dat` export files. This step requires FieldTrip; when
using Octave, the signal package is also needed.

Set the data location in [config.yaml](config.yaml). Paths are relative to the
directory containing the configuration file;
see [ENVIRONMENT.md](../../ENVIRONMENT.md) for installing the shared environment.
The commands below are run from the root of the code package.

## Running

```bash
export FIELDTRIP_ROOT=/path/to/fieldtrip
export BRENNAN_DATA_ROOT="$PWD/data/Brennan2019"
export BRENNAN_EXPORT_ROOT="$PWD/cache/Brennan2019/preprocessed"
octave --no-gui --quiet tasks/Brennan2019/preprocess.m
python main.py Brennan2019 prepare
python main.py Brennan2019 targets --device cuda
python main.py Brennan2019 run eegnet --seed 33 --device cuda
```

The configuration lists the 33 included subjects. Samples with Sentence numbers
starting at 68 are used for testing, and 20% of the earlier sentences are held out
for validation. Audio encoding uses the full audio segment as context and then
extracts a feature window of −0.5–2.5 s relative to word onset.

The Python adapter reads the `dat`, `proc`, and processing parameters from
`export_root`; raw EEG cleaning is done in the preceding FieldTrip step.

## Code and Outputs

The preprocessing script is `preprocess.m` in this directory; Python reading and
audio encoding are in `src/brennan2019_retrieval/`. The word sequence table and
EasyCap coordinates are distributed with the code in that package's `resources/`.
Preprocessing caches are written to `cache/Brennan2019/`, and training outputs to
`outputs/Brennan2019/`.
The `cache_root` and `output_root` in the configuration can be changed to other
disks.
