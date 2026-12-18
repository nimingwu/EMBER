"""Paper-described COFETT cleaning with MNE, PyPREP, AutoReject and ICLabel.

The COFETT GitHub repository does not publish its preprocessing implementation.
This reconstruction is deliberately separate from the author code and records
its exact automatic choices. Manual IC review in the paper cannot be reproduced.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
from eegbench.io import read_json, write_json


def preprocess(cfg: dict) -> dict:
    import mne
    from autoreject import AutoReject
    from mne_icalabel import label_components
    from pyprep.prep_pipeline import PrepPipeline
    from .preparation import _sheet_for_run, sentences, trials

    source = Path(cfg["dataset_root"])
    output = Path(cfg["data"]["preprocessed_root"])
    montage_path = Path(cfg["data"]["montage_file"])
    if not montage_path.is_file():
        raise FileNotFoundError(f"The Chisco same-acquisition montage is required: {montage_path}")
    files = sorted(source.glob("sub-*/ses-*/eeg/*_eeg.edf"))
    if not files:
        raise FileNotFoundError(f"No COFETT BIDS EDF files under {source}")
    montage = mne.channels.read_custom_montage(montage_path)
    complete = 0
    for path in files:
        relative = path.relative_to(source)
        destination = (
            output / relative.parent / relative.name.replace("_eeg.edf", "_preproc_raw.fif")
        )
        report = destination.with_suffix(".json")
        events_file = path.with_name(path.name.replace("_eeg.edf", "_events.tsv"))
        sheet = _sheet_for_run(Path(cfg["author_code_root"]), path)
        intervals = trials(events_file, len(sentences(sheet)))
        if destination.exists():
            if not report.is_file():
                raise ValueError(f"Cleaned FIF lacks trial rejection metadata: {destination}")
            prior = read_json(report)
            if prior.get("prep_ransac") != bool(cfg["data"].get("prep_ransac", False)):
                raise ValueError(
                    f"Existing cleaned FIF has different source or preprocessing code: {destination}"
                )
            complete += 1
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        raw = mne.io.read_raw_edf(
            path, eog=["VEO", "HEO"], stim_channel="Trigger", preload=True, verbose=False
        )
        if not np.isclose(raw.info["sfreq"], 1000):
            raise ValueError(f"Expected COFETT 1000 Hz source: {path}")
        raw.resample(500)
        raw.set_montage(montage, on_missing="raise")
        if not {"10", "111"}.issubset(raw.ch_names):
            raise ValueError(f"Expected the author's unlocated channels 10 and 111: {path}")
        raw.drop_channels(["10", "111"])
        prep = PrepPipeline(
            raw,
            {"ref_chs": "eeg", "reref_chs": "eeg", "line_freqs": np.arange(50, 250, 50)},
            montage,
            ransac=bool(cfg["data"].get("prep_ransac", False)),
        )
        prep.fit()
        cleaned = prep.raw
        cleaned.set_eeg_reference(ref_channels=[])
        cleaned.notch_filter(50, picks="eeg")
        cleaned.filter(l_freq=1, h_freq=None, picks="eeg", phase="zero")
        qc_events = np.asarray(
            [[round(start * 500) + cleaned.first_samp, 0, 1] for start, _ in intervals], dtype=int
        )
        qc_epochs = mne.Epochs(
            cleaned,
            qc_events,
            event_id={"recall": 1},
            tmin=0,
            tmax=2 - 1 / 500,
            baseline=None,
            picks="eeg",
            preload=True,
            reject_by_annotation=False,
            verbose=False,
        )
        if len(qc_epochs) != len(intervals):
            raise ValueError(f"AutoReject lost trial alignment: {path}")
        reject_log = (
            AutoReject(random_state=97, n_jobs=1, verbose=False)
            .fit(qc_epochs)
            .get_reject_log(qc_epochs)
        )
        bad_trials = np.flatnonzero(reject_log.bad_epochs).tolist()
        regression = mne.preprocessing.EOGRegression(picks="eeg", picks_artifact="eog")
        regression.fit(cleaned)
        regression.apply(cleaned)
        ica = mne.preprocessing.ICA(
            n_components=30,
            method="infomax",
            fit_params={"extended": True},
            random_state=97,
            max_iter="auto",
        )
        ica.fit(cleaned, picks="eeg")
        labels = label_components(cleaned, ica, method="iclabel")["labels"]
        excluded = [index for index, label in enumerate(labels) if label not in ("brain", "other")]
        ica.apply(cleaned, exclude=excluded)
        cleaned.save(destination, overwrite=False)
        write_json(
            report,
            {
                "source": str(path),
                "events": str(events_file),
                "sentences": str(sheet),
                "montage": str(montage_path),
                "method": "COFETT paper-described MNE/PyPREP reconstruction",
                "source_code_status": "COFETT author repository has no published preprocessing script",
                "frequency": 500,
                "prep_ransac": bool(cfg["data"].get("prep_ransac", False)),
                "dropped_unlocated_channels": ["10", "111"],
                "notch_hz": 50,
                "highpass_hz": 1,
                "lowpass_hz": None,
                "reference_metadata": "PyPREP robust reference marked with MNE ref_channels=[]",
                "autoreject_phase": "recall_first_common_2s_before_ICA",
                "autoreject_bad_trials": bad_trials,
                "trial_count": len(intervals),
                "eog_regressors": ["VEO", "HEO"],
                "ica_components": 30,
                "ica_labels": labels,
                "ica_excluded": excluded,
                "ica_review": "automatic ICLabel only; paper manual review unavailable",
                "bad_channels": cleaned.info["bads"],
            },
        )
        complete += 1
        print(f"Cleaned {complete}/{len(files)} {path.name}", flush=True)
    return {"cleaned_files": complete, "root": str(output)}
