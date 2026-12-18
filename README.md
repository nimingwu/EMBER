# EMBER

Code for **EMBER: Benchmarking EEG-to-Multimodal Retrieval and Reconstruction**.

The artifact contains two sibling components:

| Directory | Scope | Entry point | Environment |
| --- | --- | --- | --- |
| `retrieval/` | EEG-to-multimodal retrieval across image, video, and text datasets | `python main.py ...` | `retrieval/ENVIRONMENT.md` |
| `reconstruction/` | EEG-to-image, EEG-to-video, and EEG-to-text reconstruction with unified evaluation | `python benchmark.py ...` | `reconstruction/environments/` |

The two components share task splits and evaluation protocols but have separate dependency stacks. Run each from its own directory and interpreter.

## Layout

```text
EMBER/
├── README.md
├── CITATION.cff
├── LICENSE
├── retrieval/
└── reconstruction/
```

## Quick start

Retrieval:

```bash
cd retrieval
python main.py THINGS-EEG --config tasks/THINGS-EEG/config_4models.yaml plan
python main.py THINGS-EEG --config tasks/THINGS-EEG/config_4models.yaml \
  run atm_s --seed 33 --device cuda
```

Reconstruction:

```bash
cd reconstruction
python benchmark.py list
python benchmark.py run --dataset thingseeg --model only_clip --encoder atm_s \
    --subjects sub-01 --stages inference
```

See `retrieval/README.md` and `reconstruction/README.md` for the full command sets.

## Data and artifacts

Datasets, caches, checkpoints, generated outputs, and virtual environments are not
included. Runtime products stay under each component's `data/`, `cache/`,
`outputs/`, `artifacts/`, or `h5/` directories. Paths and environment variables are
documented in the component READMEs.

## Environments

- Retrieval: see `retrieval/ENVIRONMENT.md` and `retrieval/requirements.txt`.
- Reconstruction: see `reconstruction/environments/README.md`; the six pinned
  requirement files are kept separate because the image, video, and text stacks are
  not mutually compatible.

No top-level Python package is installed. Use the interpreter for the component you
run.

## Citation

Please cite the EMBER paper. The citation metadata is in `CITATION.cff`.

## Licensing

The components carry different terms:

- `reconstruction/`: Apache-2.0; see `reconstruction/pyproject.toml`.
- `retrieval/`: incorporates third-party code and resources.

Datasets, pretrained weights, model checkpoints, and generated artifacts are not
included and remain under their original terms. See `LICENSE` for the component-level
overview.
