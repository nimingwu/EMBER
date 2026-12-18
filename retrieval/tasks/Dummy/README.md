# Dummy

Use NeuralBench's `DummyPredictor` to provide fixed predictions. The target
vectors of the training and validation sets are concatenated in sample order and
averaged, the same vector is output for all test EEG, and then the same full
retrieval evaluation as for the other models is called.

## Data Preparation

First complete `prepare` and `targets` for the corresponding dataset, then Dummy
can be run. The input is `metadata.json`, `samples.jsonl`, `embeddings.json`, and
`embeddings.npy` in the data cache; no EEG model needs to be trained first.

[config.yaml](config.yaml) lists 15 dataset/condition caches, including the
separately stored Grootswagers2019 5 Hz and 20 Hz. See
[ENVIRONMENT.md](../../ENVIRONMENT.md) for the shared installation steps.

## Running

Run from the root of the code package:

```bash
python main.py Dummy plan
python main.py Dummy run zuco1
python main.py Dummy run grootswagers2019_5hz
python main.py Dummy run all
```

To specify a different cache location, use `--cache /path/to/cache`, for example:

```bash
python main.py Dummy run zuco1 --cache /path/to/zuco1
```

Text and audio targets are first normalized using statistics fitted on training
samples, and then the training, validation, and test targets are transformed. The
mean is still computed jointly from the training and validation targets; image and
video targets use the extracted features directly. The sample weights and chunking
for normalization follow the training entry point.

## Code and Outputs

The implementation is in `src/eegbench/dummy.py`. Evaluation outputs are in
`outputs/Dummy/` and include Top-1, Top-5, Top-10, median rank, as well as the
number of candidates and the number of subject–target queries.
