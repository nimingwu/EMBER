# EMBER Retrieval

Retrieval component of EMBER: EEG trials are aligned with frozen image, video and
text embeddings and ranked against a candidate gallery. Runtime artifacts (EEG
caches, outputs, checkpoints, logs, virtual environment) are not included.

## Models

- Foundation models: LaBraM, REVE, LUNA
- Task-specific encoders: ShallowFBCSPNet, Deep4Net, EEGNet, BDTCN, ATCNet,
  EEGConformer, SimpleConvTimeAgg, CTNet, ATM-S, ENIGMA, GLIM, EEGVid

Implemented under `src/eegbench/models/` and the pinned NeuralBench stack. Each
model follows the benchmark protocol: the encoder and output head are rebuilt at
the target embedding dimension (image 1536, video 1408, text 768).

## Layout

- `main.py` — task dispatcher
- `src/` — model implementations and dataset adapters
- `tasks/` — per-dataset YAML configs (`config.yaml`, `config_4models.yaml`)
- `tests/` — smoke and contract tests
- `vendor/` — pinned NeuralBench/ATM sources

## Environment

Use the documented Python 3.12 environment; see `ENVIRONMENT.md`. The original
runtime used a conda base interpreter and a `.venv` created with
`--system-site-packages`; the `.venv` itself is not included.

## Example commands

```bash
python main.py THINGS-EEG plan
python main.py THINGS-EEG --config tasks/THINGS-EEG/config.yaml \
  run labram --seed 33 --device cuda
```
