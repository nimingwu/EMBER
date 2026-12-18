# EMBER Reconstruction

A unified multimodal EEG benchmark covering the three generation tasks
EEG-to-Image, EEG-to-Video, and EEG-to-Text, plus retrieval evaluation on the
existing EEGBench tracks. The framework is implemented once, and the EEG
encoders are pluggable; baselines keep their own fixed encoders.

This directory is the reconstruction component of EMBER (Python package
`eeg2mm-bench`).

## Environment

The three generation tasks and retrieval use mutually incompatible dependencies,
especially the versions of torch, diffusers, and transformers, so no single
interpreter can run all of them. The repository provides six pinned
requirements files under `environments/`, organized by purpose; create a
separate virtual environment for each category. The repository itself does not
need to be installed; run it directly from the repository root.

| Environment | Purpose | Python | Install file |
| --- | --- | --- | --- |
| image | Base dependencies of the image framework (atm_s / enigma_cnn / reve) and ENIGMA | 3.11 | `environments/image.txt` |
| image-braindecode | Adds the LaBraM encoder (`braindecode==1.3.2`) | 3.11 | `environments/image-braindecode.txt` |
| image-luna | Adds the LUNA encoder (`rotary-embedding-torch`) | 3.11 | `environments/image-luna.txt` |
| video | EEG-to-Video framework (five encoders), EEGVid Orig, EEG2Video Orig | 3.10 | `environments/video.txt` |
| text | GLIM text framework (four encoders), GLIM Orig, EEG2Text Orig, RAG Orig | 3.9 | `environments/text.txt` |
| retrieval | EEGBench retrieval | 3.12 | `environments/retrieval.txt` |

Images are split into three files to document the additional dependencies:
LaBraM requires `braindecode==1.3.2`, and LUNA requires
`rotary-embedding-torch`. All three sets can be installed into a single
environment and run in one pass; the installation steps below are written for
one environment.
If a local environment already exists, it can be reused directly; when running
only a single encoder, you can also install just the corresponding minimal
dependencies.

```bash
cd reconstruction

# Image: one environment with all five encoders
# The last two files are additional dependencies; install them with --no-deps
# so braindecode does not upgrade mne above 1.11.
python3.11 -m venv .venv-image
.venv-image/bin/pip install -U pip
.venv-image/bin/pip install -r environments/image.txt
.venv-image/bin/pip install --no-deps -r environments/image-braindecode.txt
.venv-image/bin/pip install --no-deps -r environments/image-luna.txt

# Video
python3.10 -m venv .venv-video
.venv-video/bin/pip install -U pip
.venv-video/bin/pip install -r environments/video.txt

# Text
python3.9 -m venv .venv-text
.venv-text/bin/pip install -U pip
.venv-text/bin/pip install -r environments/text.txt

# Retrieval: besides the requirements, the four NeuroAI packages are needed;
# see environments/README.md for the steps
python3.12 -m venv .venv-retrieval
.venv-retrieval/bin/pip install -U pip
.venv-retrieval/bin/pip install -r environments/retrieval.txt
```

If the required minor version is not available on the machine, first create a
base interpreter of the same version with conda, then run `python -m venv` on
top of it.

Run commands with the interpreter of the corresponding environment; there is no
need to activate the environment first:

```bash
.venv-image/bin/python benchmark.py run --dataset thingseeg --model only_clip \
    --encoder atm_s --subjects sub-01 --stages inference

.venv-image/bin/python benchmark.py run --dataset thingseeg --model only_clip \
    --encoder labram --subjects sub-01

.venv-image/bin/python benchmark.py run --dataset thingseeg --model only_clip \
    --encoder luna --subjects sub-01

.venv-video/bin/python benchmark.py run --dataset seed_dv --model eeg2video \
    --encoder eegnet --subjects sub-01

.venv-text/bin/python benchmark.py run --dataset zuco2 --model glim \
    --encoder labram --subjects YAC
```

Before running, you can use `benchmark.py env` to check which environments the
current interpreter satisfies and which packages are missing; add `--json` for
machine-readable output. If the wrong environment is selected, the CLI reports
an error before importing the framework and indicates which file under
`environments/` should be used instead.

Environments hand off only through artifacts (HDF5, checkpoints, evaluation
reports), so there is no need to merge the dependencies into a single
interpreter. Retrieval is the exception: it calls EEGBench's own interpreter, so
`EEG2X_EEGBENCH_PYTHON` must point to the retrieval environment. AVDE also runs
in a separate environment (Python 3.10). See `environments/README.md` for details.

## Machine paths

Each filesystem root is read from an environment variable, which must be set
before running the benchmark:

| Variable | Purpose |
| --- | --- |
| `EMBER_DATA_ROOT` | dataset directories (one sub-directory per dataset) |
| `EMBER_MODEL_ROOT` | pretrained EEG encoder checkpoints |
| `EMBER_HF_CACHE` | HuggingFace cache |
| `EMBER_NLTK_DATA` | NLTK data directory |
| `EMBER_SHARED_CACHE` | shared reconstruction cache |
| `EMBER_CUDA_HOME` | CUDA toolkit directory |

Dataset directory names and the checkpoint layout are resolved relative to these
roots.

## Usage

The commands below are run with the current environment's interpreter;
`python -m eeg2x` is equivalent to `benchmark.py`.

```bash
python -m eeg2x list
python -m eeg2x env

python -m eeg2x run --dataset thingseeg --model only_clip --encoder luna \
                    --subjects all --stages inference
python -m eeg2x preprocess --dataset nod --encoder labram --subjects sub-01
python -m eeg2x verify --dataset thingseeg --encoder atm_s --subject sub-01

# Train from scratch: encoder + Linear_1(feature_dim, 1024), then train
# Linear_2(1024, 1024) to replace the diffusion prior. Existing checkpoints are
# skipped by default; --overwrite forces retraining.
python -m eeg2x run --dataset thingseeg --model only_clip --encoder atm_s \
                    --subjects sub-02 --stages train embed project generate evaluate

# Video training from scratch: Scheme D, two stages. Checkpoints are written to
# artifacts/<dataset>/eeg2video/<subject>/<encoder>/checkpoints;
# subsequent inference prefers this checkpoint and falls back to the video
# repository's clean track only when it is missing.
python -m eeg2x run --dataset seed_dv --model eeg2video --encoder labram \
                    --subjects sub-01 --stages train \
                    --video-stage-one-epochs 200 --video-stage-two-epochs 150 \
                    --video-batch-size 32

# Text training from scratch: the four GLIM variants (glim/labram/luna/reve).
# Checkpoints are written to
# artifacts/<dataset>/glim/<encoder>/checkpoints, and subsequent inference
# prefers them. 
python -m eeg2x run --dataset zuco2 --model glim --encoder labram \
                    --subjects all --stages train inference \
                    --text-epochs 200 --text-devices 4

# Noise control: freeze the weights and replace the test-set EEG with N(0,1).
# Artifacts go to <clean root>/noise_control/ and never overwrite clean results.
python -m eeg2x run --dataset thingseeg --model only_clip --encoder luna \
                    --subjects sub-01 --noise gaussian
```

Production runs require the environment variable `PYTHONHASHSEED=2000`, and the
global seed is fixed at 2000.

## Notes

* **braindecode must be 1.3.2**: newer releases have a different LaBraM
  architecture and cannot load existing checkpoints.
* Preprocessing artifacts and run artifacts must stay inside the benchmark
  repository; this is a traceability requirement.
* Evaluation reports carry a `task_contract` field: the sampling rate, channel
  table, time window, and preprocessing steps read from the artifact HDF5, plus
  the metrics and direction actually used by the task. The framework's
  `run_config.json` records the same contract.
