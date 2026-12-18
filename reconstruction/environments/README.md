# Environment Notes

The benchmark does not assume that it runs in a single Python environment.
Different frameworks and baselines depend on different packages and
versions, and locking them into one environment only constrains them against each
other. This directory provides several pinned specifications organized by purpose:

| File | Purpose | Python |
| --- | --- | --- |
| `image.txt` | Base dependencies of the Only-CLIP framework (atm_s / reve / enigma_cnn) and ENIGMA | 3.11 |
| `image-braindecode.txt` | Adds LaBraM on top of `image.txt` (braindecode==1.3.2) | 3.11 |
| `image-luna.txt` | Adds LUNA on top of `image.txt` (rotary-embedding-torch==0.8.9) | 3.11 |
| `video.txt` | EEG-to-Video framework and EEGVid / EEG2Video Orig | 3.10 |
| `text.txt` | GLIM text framework and GLIM Orig | 3.9 |
| `retrieval.txt` | EEGBench retrieval (NeuralBench stack) | 3.12 |

The three sets of image dependencies can be installed into the same environment.
The unified framework uses this single environment to run atm, labram,
reve, and luna on the four datasets, and ENIGMA is included as well; AVDE uses
a separate environment, see below.

## Creating Environments

For images, install all three sets of dependencies
into one environment. `image-braindecode.txt` and `image-luna.txt` are additional
dependencies; install them with `--no-deps` so that braindecode's metadata does
not upgrade mne above 1.11, which would break the preprocessing and
numerical results:

```bash
python3.11 -m venv .venv-image
.venv-image/bin/pip install -U pip
.venv-image/bin/pip install -r environments/image.txt
.venv-image/bin/pip install --no-deps -r environments/image-braindecode.txt
.venv-image/bin/pip install --no-deps -r environments/image-luna.txt
```

When running only atm_s, reve, enigma_cnn, or ENIGMA, installing just
`environments/image.txt` is sufficient; this yields a smaller environment than
installing all three sets.

The same applies to video and text:

```bash
python3.10 -m venv .venv-video
.venv-video/bin/pip install -r environments/video.txt

python3.9 -m venv .venv-text
.venv-text/bin/pip install -r environments/text.txt
```