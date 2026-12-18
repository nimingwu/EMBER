# Environment and Installation

Python 3.12 is used. Full preprocessing and GPU training are primarily done on
Linux; raw data processing for Brennan2019 additionally requires FieldTrip, and
video reading requires FFmpeg (the executable is provided by `imageio-ffmpeg`).

Install from the root of the code package:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -c constraints.txt -r requirements.txt
```

GPU training requires CUDA builds of PyTorch, torchaudio, and torchvision that
match the driver. These three packages use mutually matching versions; the
project requires PyTorch 2.5.1 or later. If a CUDA build of PyTorch is already
installed, you can run the last two installation commands directly in that
environment.

The pinned NeuroAI and ATM source trees are provided under `vendor/`. NeuroAI's
neuralbench, neuralset, neuraltrain, and neuralfetch share the source commit
`096c01a13f32efb3da9de6a015fa40dd01c4e450`, whose package version is 0.2.3; ATM
uses `49cb3a20a0c1fd35fd2955f78d0e4d0f2939c70d`. The installation constraints use
Transformers 4.57.6 and Braindecode 1.8.1.

## Machine paths

Dataset roots in `tasks/*/config.yaml` are written as `${EMBER_*}` placeholders and
expanded when the configuration is loaded. Each variable must be set before
running the benchmark:

| Variable | Purpose |
| --- | --- |
| `EMBER_DATA_ROOT` | dataset directories |
| `EMBER_EEGBENCH_ROOT` | EEGBench checkout holding per-task channel files |
| `EMBER_MODEL_ROOT` | pretrained model checkpoints |
| `EMBER_HF_CACHE` | HuggingFace cache |
| `EMBER_NLTK_DATA` | NLTK data directory |
| `EMBER_SHARED_CACHE` | shared cache directory |

## Usage

The 14 dataset directories under `tasks/` each provide configuration and run
instructions, plus `Dummy/`. `src/` holds the shared retrieval implementation and
the dataset adapters. Model definitions, losses, and target encoding call
NeuroAI; the unified package version is `0.1.0`.

```bash
python main.py --help
python main.py ZuCo1 --help
python main.py ZuCo1 plan
```

You can also run the entry point for a specific task from any directory:

```bash
python /path/to/EEGBench/tasks/ZuCo1/main.py plan
```

Paths in each configuration file are relative to the directory containing that
file. By default, raw data is placed in `data/<dataset>/`, and generated caches
and run outputs are written to `cache/` and `outputs/`, respectively. Use a
different configuration with `--config /path/to/config.yaml`.

The first time targets are extracted or a Foundation model is built, pretrained
models are downloaded from Hugging Face; complete the account authorization as
required on the model page. Model files are stored in the local download cache.

## Checks

```bash
python -m pip install -e '.[test]'
python -m pytest
```

The tests check task configuration, target normalization, Dummy evaluation, and
model input settings. Actual data preparation and GPU training follow each
dataset README.
