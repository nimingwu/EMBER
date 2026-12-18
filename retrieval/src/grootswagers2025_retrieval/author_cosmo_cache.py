"""Adapt the authors' CoSMoMVPA clean_rawdata exports without reprocessing EEG."""

from pathlib import Path
import json
import h5py, numpy as np
from eegbench.preprocessing import CacheWriter, channel_metadata
from eegbench.splits import split_groups
from eegbench.input_processing import recording_statistics

CHANNELS = [
    "Fp1",
    "Fz",
    "F3",
    "F7",
    "F9",
    "FC5",
    "FC1",
    "C3",
    "T7",
    "CP5",
    "CP1",
    "Pz",
    "P3",
    "P7",
    "P9",
    "O1",
    "Oz",
    "O2",
    "P10",
    "P8",
    "P4",
    "CP2",
    "CP6",
    "T8",
    "C4",
    "Cz",
    "FC2",
    "FC6",
    "F10",
    "F8",
    "F4",
    "Fp2",
]


def _read(path):
    with h5py.File(path, "r") as f:
        x = np.asarray(f["ds/samples"], dtype=np.float32)
        chan = np.asarray(f["ds/fa/chan"]).reshape(-1).astype(int)
        tim = np.asarray(f["ds/fa/time"]).reshape(-1).astype(int)
        stim = np.asarray(f["ds/sa/stimnum"]).reshape(-1).astype(int)
        refs = f["ds/a/fdim/values"][()].reshape(-1)
        labels = [
            "".join((chr(int(c)) for c in f[r][()].reshape(-1))) for r in f[refs[0]][()].reshape(-1)
        ]
        times = f[refs[1]][()].reshape(-1)
    nchan, ntime = (int(chan.max()), int(tim.max()))
    if x.shape[0] != nchan * ntime or x.shape[1] != stim.size:
        raise ValueError(f"{path}: unexpected CoSMo shape {x.shape}")
    data = x.reshape(nchan, ntime, stim.size, order="F").transpose(2, 0, 1)
    padded = np.zeros((data.shape[0], len(CHANNELS), data.shape[2]), dtype=np.float32)
    if len(labels) != nchan or len(set(labels)) != nchan or set(labels) - set(CHANNELS):
        raise ValueError(f"{path}: invalid author channel labels {labels}")
    if not np.array_equal(chan, np.tile(np.arange(1, nchan + 1), ntime)) or not np.array_equal(
        tim, np.repeat(np.arange(1, ntime + 1), nchan)
    ):
        raise ValueError(f"{path}: unexpected feature ordering")
    if ntime != 450 or not np.allclose(np.diff(times), 2):
        raise ValueError(f"{path}: unexpected time grid")
    padded[:, [CHANNELS.index(label) for label in labels], :] = data
    data = padded
    return (data, stim, labels)


def prepare_author(dataset_root, out):
    from types import SimpleNamespace

    return _prepare(SimpleNamespace(dataset_root=str(dataset_root), out=str(out)))


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--cache-root", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    print(json.dumps(_prepare(a)))


def _prepare(a):
    src = Path(a.dataset_root) / "derivatives" / "cosmomvpa"
    files = sorted(src.glob("sub-*_cosmomvpa_clean_rawdata.mat"))
    if len(files) != 42:
        raise SystemExit(f"expected 42 author exports, found {len(files)}")
    out = Path(a.out)
    writer = CacheWriter(out)
    targets = {}
    sources = []
    normalizers = {}
    channels_by_subject = {}
    info = channel_metadata(CHANNELS, "standard_1020")
    for path in files:
        data, stim, labels = _read(path)
        subject = path.name.split("_")[0]
        channels_by_subject[subject] = labels
        normalizers[subject] = recording_statistics(
            data.transpose(1, 0, 2).reshape(32, -1) * 1e-06, baseline_corrected=False
        )
        for i, (eeg, s) in enumerate(zip(data, stim)):
            if not 1 <= s <= 200:
                raise ValueError(f"{path}: invalid stimulus {s}")
            target_id = f"stim-{s:03d}"
            matches = sorted(
                (Path(a.dataset_root) / "code" / "experiment" / "stimuli").glob(
                    f"stim{s:03d}_*.png"
                )
            )
            if len(matches) != 1:
                raise ValueError(f"expected one stimulus file for {s}, found {len(matches)}")
            image = matches[0]
            targets[target_id] = {
                "image": str(image),
                "stimulusnumber": int(s),
                "stimulusname": image.name,
            }
            writer.add(
                eeg * 1e-06,
                {
                    "sample_id": f"{subject}/trial-{i:04d}",
                    "subject": subject,
                    "recording_id": subject,
                    "target_id": target_id,
                    "valid_length": eeg.shape[-1],
                    "split": "unassigned",
                },
            )
        sources.append({"path": str(path)})
    assignments = split_groups(targets, 0.2, 0.1, 33)
    for row in writer.rows:
        row["split"] = assignments[row["target_id"]]
    writer.finish(
        {
            "dataset": "grootswagers2025",
            "modality": "image",
            "frequency": 500.0,
            "preprocessing": "author_derivatives_cosmomvpa_clean_rawdata",
            "preprocessing_order": [
                "author_rereference",
                "author_clean_rawdata",
                "author_interpolate_and_rereference",
                "author_lowpass_40",
                "author_epoch_-0.1_0.8",
            ],
            "split_policy": "stimulus_disjoint",
            "input_protocol": "neuralbench_amplitude_v1",
            "eeg_unit": "V",
            "author_source": "ds005106/derivatives/cosmomvpa",
            "channel_source": "author labels mapped into canonical 32 channels; missing channels zero filled",
            "recording_normalizers": normalizers,
            "normalizer_scope": "author_retained_epochs_concatenated_per_recording",
            "channels_by_subject": channels_by_subject,
            **info,
        },
        targets,
        {
            "author_exports": len(files),
            "unit_conversion": "uV_to_V at cache boundary",
            "samples": len(writer.rows),
        },
    )
    return {
        "cache": str(out),
        "subjects": len(files),
        "samples": len(writer.rows),
        "shape": writer.shape,
    }


if __name__ == "__main__":
    main()
