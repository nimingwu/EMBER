"""Versioned, model-independent preprocessing profiles."""
from __future__ import annotations

from eeg2x.protocol import PreprocessingProfile, ProcessingStep


def _p(profile_id, task_id, *steps, version="1.0.0"):
    return PreprocessingProfile(
        profile_id=profile_id, task_id=task_id,
        steps=tuple(ProcessingStep(name=n, fit_scope=s, parameters=v)
                    for n, s, v in steps),
        version=version,
    )


READ_BV = ("read_brainvision", "none", {"type": "eeg", "units": "uV"})
RS250 = ("resample_poly", "none", {"target_hz": 250.0})
RS200 = ("resample_poly", "none", {"target_hz": 200.0})
RS256 = ("resample_poly", "none", {"target_hz": 256.0})
IMAGE_EPOCH = ("epoch", "none", {"t_pre_sec": 0.0, "t_post_sec": 1.0})
MNN = ("mnn_whiten", "train", {
    "covariance": "ledoit_wolf", "output_units": "dimensionless_whitened"})



ATM_IMAGE_EPOCH = ("epoch", "none", {
    "interval_sec": [-0.2, 1.0], "interval_semantics": "half_open",
    "event_source": "stim_trigger_rising_edge",
})
ATM_BASELINE = ("baseline", "none", {
    "interval_sec": [-0.2, 0.0], "interval_semantics": "half_open",
    "operation": "subtract_channel_mean",
})
ATM_IMAGE_CROP = ("crop", "none", {
    "interval_sec": [0.0, 1.0], "interval_semantics": "half_open",
    "n_samples": 250,
})
REVE_IMAGE_CROP = ("crop", "none", {
    "interval_sec": [0.0, 1.0], "interval_semantics": "half_open",
    "n_samples": 200,
})
LABRAM_IMAGE_CROP = ("crop", "none", {
    "interval_sec": [0.0, 1.0], "interval_semantics": "half_open",
    "n_samples": 200,
})








NOD_READ_CLEAN = ("read_dataset_clean_continuous", "none", {
    "source": "NOD-EEG/derivatives/preprocessed/raw/"
              "<sub>_ses-ImageNetNN_task-ImageNet_run-NN_eeg_clean.fif",
    "source_format": "MNE_FIF_continuous",
    "sampling_rate_hz": 250.0,
    "dataset_provided_preprocessing": [
        "0.1-100 Hz band-pass",
        "RANSAC bad-channel detection with spherical-spline interpolation",
        "50-Hz Zapline (line noise and harmonics)",
        "average EEG reference",
        "ICA artifact regression (fit 1-100 Hz, applied to the 0.1-100 Hz series)",
    ],
    "already_applied_by_dataset": True,
    "derived_inputs_used": False,
})
NOD_EPOCH = ("epoch", "none", {
    "interval_sec": [-0.1, 0.8], "interval_semantics": "mne_tmin_tmax_inclusive",
    "event": "stim_on", "event_source": "dataset_clean_fif_annotations",
    "source_sampling_rate_hz": 250.0, "output_samples": 226,
})
NOD_BASELINE = ("baseline", "none", {
    "interval_sec": [-0.1, 0.0], "interval_semantics": "half_open",
    "operation": "subtract_channel_mean",
})
NOD_EXCLUDE_EOG = ("exclude_channels", "none", {
    "exclude_names": ["HEO", "VEO"], "keep_eeg_channels": 62})
NOD_UNIT_CONVERSION = ("unit_conversion", "none", {
    "from": "V", "to": "uV", "reason": "stable_optimization_scale"})
NOD_RS200 = ("resample_poly", "none", {"target_hz": 200.0, "output_samples": 181})
NOD_RS256 = ("resample_poly", "none", {"target_hz": 256.0, "output_samples": 232})
NOD_PAD_200 = ("pad_right", "none", {
    "valid_samples": 181, "pad_samples": 19, "output_samples": 200,
    "value": 0.0, "reason": "encoder_requires_one_second_at_200hz",
})
NOD_PAD_LUNA = ("pad_right", "none", {
    "valid_samples": 232, "pad_samples": 48, "output_samples": 280,
    "value": 0.0, "reason": "pretrained_patch_size_40",
})
NOD_CLASS_SPLIT = ("class_split", "none", {
    "n_classes": 1000, "n_train_classes": 800, "n_test_classes": 200,
    "selection": "seeded_random_without_replacement", "seed": 2000,
    "split_unit": "class_id", "class_disjoint": True,
})
NOD_AGGREGATE = ("aggregate_repetitions", "none", {
    "train": "retain_all_available_class_trials",
    "test": "mean_by_class_across_sessions",
})
NOD_MNN = ("mnn_whiten", "train", {
    "covariance": "ledoit_wolf",
    "fit_unit": "training_classes_only_per_session",
    "apply_to": "train_and_test_before_test_average",
    "output_units": "dimensionless_whitened",
})
LUNA_IMAGE_CROP = ("crop", "none", {
    "interval_sec": [0.0, 1.0], "interval_semantics": "half_open",
    "n_samples": 256,
})
LUNA_ZSCORE = ("per_channel_zscore", "none", {
    "fit_unit": "individual_sample_before_padding", "std_correction": 1,
    "epsilon": 1e-8,
})
LUNA_PAD = ("pad_right", "none", {
    "valid_samples": 256, "pad_samples": 24, "output_samples": 280,
    "value": 0.0, "reason": "pretrained_patch_size_40",
})









GROOTSWAGERS_READ = ("read_brainvision_raw", "none", {
    "source": "ds004018/sub-XX/eeg/sub-XX_task-rsvp_run-0N_eeg.vhdr",
    "events": "matching *_events.tsv (onset column in samples)",
    "sampling_rate_hz": 1000.0,
    "dataset_provided_preprocessing": [
        "Cz online reference (kept, the paper does not re-reference)",
    ],
})
GROOTSWAGERS_FILTER = ("bandpass", "none", {
    "band_hz": [0.1, 100.0], "design": "hamming_windowed_fir",
    "reason": "Grootswagers2019 NeuroImage paper filter",
})
GROOTSWAGERS_RS250 = ("resample_poly", "none", {"source_hz": 1000.0, "target_hz": 250.0})
GROOTSWAGERS_EPOCH = ("epoch", "none", {
    "interval_sec": [-0.1, 1.0], "interval_semantics": "mne_tmin_tmax_inclusive",
    "event": "stim_on_non_target", "output_samples": 276,
    "reason": "Grootswagers2019 paper epoch for non-target stimuli",
})
GROOTSWAGERS_STIMULUS_SPLIT = ("stimulus_split", "none", {
    "n_stimuli": 200, "n_train_stimuli": 180, "n_test_stimuli": 20,
    "seed": 2000, "split_unit": "stimulus",
    "selection": "seeded_random_without_replacement",
    "n_sequences_per_speed": 40,
    "reason": "THINGS-EEG2's 1654/200 disjoint-concept ratio applied to the 200 "
              "stimuli, so the reconstruction task is unseen-stimulus",
})
GROOTSWAGERS_AGGREGATE = ("aggregate_repetitions", "none", {
    "train": "retain_all_trials_of_training_stimuli",
    "test": "mean_by_held_out_stimulus_across_all_sequences",
})
GROOTSWAGERS_MNN = ("mnn_whiten", "train", {
    "covariance": "ledoit_wolf",
    "fit_unit": "training_trials_per_speed_session",
    "apply_to": "train_and_test_before_test_average",
    "output_units": "dimensionless_whitened",
    "benchmark_addition": "the paper applies no whitening",
})
GROOTSWAGERS_UNITS = ("unit_conversion", "none", {"from": "V", "to": "uV"})










G2025_READ = ("read_eeglab_raw", "none", {
    "source": "ds005106/sub-XXX/eeg/sub-XXX_task-fix_eeg.set",
    "source_format": "EEGLAB_set_continuous",
    "sampling_rate_hz": 500.0,
    "dataset_provided_preprocessing": [],
})
G2025_BAD_CHANNELS = ("bad_channel_interpolation", "none", {
    "detector": "flat_line_and_robust_log_variance_outlier",
    "threshold_z": 4.0, "interpolation": "spherical_spline",
    "reason": "the paper's clean_rawdata removes ~6.5 channels per infant",
})
G2025_FILTER_PAPER = ("bandpass", "none", {
    "band_hz": [0.5, 40.0], "design": "hamming_windowed_fir",
    "reason": "Grootswagers2025 paper filter (0.5 Hz clean_rawdata high-pass + 40 Hz FIR)",
})
G2025_FILTER_WIDE = ("bandpass", "none", {
    "band_hz": [0.1, 100.0], "design": "hamming_windowed_fir",
    "reason": "user-requested wide band; differs from the paper",
})
G2025_NOTCH = ("notch", "none", {
    "frequencies_hz": [50.0], "design": "hamming_windowed_fir",
    "reason": "the wide band re-admits 50 Hz line noise that the paper's 40 Hz low-pass removed",
})
G2025_REFERENCE = ("reference", "none", {"scheme": "average"})
G2025_BAD_SEGMENTS = ("bad_segment_rejection", "none", {
    "rule": "peak_to_peak > median + 5 * 1.4826 * MAD", "scope": "any_channel_per_epoch",
    "reason": "the paper's clean_rawdata removes ~1.5 % of segments",
})
G2025_RS250 = ("resample_poly", "none", {"source_hz": 500.0, "target_hz": 250.0})
G2025_EPOCH = ("epoch", "none", {
    "interval_sec": [-0.1, 0.8], "interval_semantics": "mne_tmin_tmax_inclusive",
    "event": "stim_on", "output_samples": 226,
    "reason": "Grootswagers2025 paper epoch",
})





G2025_STIMULUS_SPLIT = ("stimulus_split", "none", {
    "split_unit": "stimulus", "n_train_stimuli": 180, "n_test_stimuli": 20,
    "seed": 2000, "selection": "seeded_random_without_replacement",
    "matches_dataset": "grootswagers-image-atm-v1",
})
G2025_STIMULUS_AGGREGATE = ("aggregate_repetitions", "none", {
    "train": "retain_every_presentation_of_a_training_stimulus",
    "test": "mean_by_stimulus_across_all_presentations",
})
G2025_MNN = ("mnn_whiten", "train", {
    "covariance": "ledoit_wolf", "fit_unit": "training_trials",
    "apply_to": "train_and_test_before_test_average",
    "output_units": "dimensionless_whitened",
    "benchmark_addition": "the paper applies no whitening",
})
G2025_UNITS = ("unit_conversion", "none", {"from": "V", "to": "uV"})
G2025_CROP_POST = ("crop", "none", {
    "interval_sec": [0.0, 1.0], "interval_semantics": "half_open", "n_samples": 200,
    "reason": "one-second encoder contract; only 0.8 s post-stimulus exist",
})

GROOTSWAGERS_CROP_POST = ("crop", "none", {
    "interval_sec": [0.0, 1.0], "interval_semantics": "half_open", "n_samples": 250,
    "reason": "one-second encoder contract after removal of the pre-stimulus 100 ms",
})
GROOTSWAGERS_RS200 = ("resample_poly", "none", {
    "source_hz": 250.0, "target_hz": 200.0, "output_samples": 200})
GROOTSWAGERS_RS256 = ("resample_poly", "none", {
    "source_hz": 250.0, "target_hz": 256.0, "output_samples": 256})


PROFILES = {
    "thingseeg-image-nice-v1": _p("thingseeg-image-nice-v1", "eeg_to_image",
        ("read_osf_numpy", "none", {}), RS250, IMAGE_EPOCH, MNN),
    "thingseeg-image-atm-v1": _p("thingseeg-image-atm-v1", "eeg_to_image",
        ("read_osf_numpy_raw", "none", {
            "allowed_basenames": ["raw_eeg_training.npy", "raw_eeg_test.npy"],
            "derived_inputs_forbidden": True,
            "source_filtering": "dataset_provided_filtered_raw",
        }), ATM_IMAGE_EPOCH, ATM_BASELINE, RS250, ATM_IMAGE_CROP,
        ("select_repetitions", "none", {
            "seed": 2000,
            "train_per_image_condition_per_session": 2,
            "test_per_concept_per_session": 20,
        }), MNN,
        ("aggregate_repetitions", "none", {
            "train": "retain_selected_trials",
            "test": "mean_by_concept_across_sessions",
        })),
    "thingseeg-image-reve-nice-v1": _p(
        "thingseeg-image-reve-nice-v1", "eeg_to_image",
        ("read_osf_numpy", "none", {"derived_inputs_forbidden": True}),
        RS200, IMAGE_EPOCH, MNN),
    "thingseeg-image-reve-atm-v1": _p(
        "thingseeg-image-reve-atm-v1", "eeg_to_image",
        ("read_osf_numpy_raw", "none", {
            "allowed_basenames": ["raw_eeg_training.npy", "raw_eeg_test.npy"],
            "derived_inputs_forbidden": True,
            "source_filtering": "dataset_provided_filtered_raw",
        }), ATM_IMAGE_EPOCH, ATM_BASELINE, RS200, REVE_IMAGE_CROP,
        ("select_repetitions", "none", {
            "seed": 2000,
            "train_per_image_condition_per_session": 2,
            "test_per_concept_per_session": 20,
        }), MNN,
        ("aggregate_repetitions", "none", {
            "train": "retain_selected_trials",
            "test": "mean_by_concept_across_sessions",
        })),
    "thingseeg-image-labram-atm-v1": _p(
        "thingseeg-image-labram-atm-v1", "eeg_to_image",
        ("read_osf_numpy_raw", "none", {
            "allowed_basenames": ["raw_eeg_training.npy", "raw_eeg_test.npy"],
            "derived_inputs_forbidden": True,
            "source_filtering": "dataset_provided_filtered_raw",
        }), ATM_IMAGE_EPOCH, ATM_BASELINE, RS200, LABRAM_IMAGE_CROP,
        ("select_repetitions", "none", {
            "seed": 2000,
            "train_per_image_condition_per_session": 2,
            "test_per_concept_per_session": 20,
        }), MNN,
        ("aggregate_repetitions", "none", {
            "train": "retain_selected_trials",
            "test": "mean_by_concept_across_sessions",
        })),
    "thingseeg-image-luna-nice-v1": _p(
        "thingseeg-image-luna-nice-v1", "eeg_to_image",
        ("read_osf_numpy_raw", "none", {
            "allowed_basenames": ["raw_eeg_training.npy", "raw_eeg_test.npy"],
            "derived_inputs_forbidden": True,
            "source_filtering": "dataset_provided_filtered_raw",
        }), RS256, IMAGE_EPOCH, MNN, LUNA_ZSCORE, LUNA_PAD),
    "thingseeg-image-luna-atm-v1": _p(
        "thingseeg-image-luna-atm-v1", "eeg_to_image",
        ("read_osf_numpy_raw", "none", {
            "allowed_basenames": ["raw_eeg_training.npy", "raw_eeg_test.npy"],
            "derived_inputs_forbidden": True,
            "source_filtering": "dataset_provided_filtered_raw",
        }), ATM_IMAGE_EPOCH, ATM_BASELINE, RS256, LUNA_IMAGE_CROP,
        ("select_repetitions", "none", {
            "seed": 2000,
            "train_per_image_condition_per_session": 2,
            "test_per_concept_per_session": 20,
        }), MNN,
        ("aggregate_repetitions", "none", {
            "train": "retain_selected_trials",
            "test": "mean_by_concept_across_sessions",
        }), LUNA_ZSCORE, LUNA_PAD),


    "nod-image-nice-v1": _p("nod-image-nice-v1", "eeg_to_image",
        ("read_eeglab", "none", {}), RS250, IMAGE_EPOCH, MNN),
    "nod-image-nice-paper-v1": _p(
        "nod-image-nice-paper-v1", "eeg_to_image",
        ("read_openneuro_preprocessed_epochs", "none", {
            "source": "NOD-EEG derivatives/preprocessed/epochs",
            "format": "MNE-EpochsFIF",
            "dataset_preprocessing": "NOD-paper-six-step-pipeline",
        }),
        ("downsample", "none", {
            "target_hz": 250.0,
            "already_applied_by_dataset": True,
        }),
        ("bad_sensor_interpolation", "none", {
            "detector": "RANSAC",
            "interpolation": "spherical_splines",
            "already_applied_by_dataset": True,
        }),
        ("zapline", "none", {
            "line_frequency_hz": 50.0,
            "already_applied_by_dataset": True,
        }),
        ("average_reference", "none", {
            "reference": "mean_of_all_EEG_channels",
            "already_applied_by_dataset": True,
        }),
        ("ica_artifact_rejection", "none", {
            "fit_band_hz": [1.0, 100.0],
            "apply_band_hz": [0.1, 100.0],
            "component_selection": ["MNE-ICALabel", "manual_inspection"],
            "already_applied_by_dataset": True,
        }),
        ("epoch", "none", {
            "interval_sec": [-0.1, 0.8],
            "interval_semantics": "MNE_tmin_tmax_inclusive",
            "event": "stim_on",
            "already_applied_by_dataset": True,
        }),
        ("baseline", "none", {
            "interval_sec": [-0.1, 0.0],
            "operation": "subtract_channel_mean",
            "already_applied_by_dataset": True,
        }),
        ("class_split", "none", {
            "n_classes": 1000,
            "n_train_classes": 800,
            "n_test_classes": 200,
            "selection": "seeded_random_without_replacement",
            "seed": 42,
            "split_unit": "class_id",
            "class_disjoint": True,
        }),
        ("aggregate_repetitions", "none", {
            "train": "retain_all_available_class_trials",
            "test": "mean_by_class_across_sessions",
        }),
        ("mnn_whiten", "train", {
            "covariance": "ledoit_wolf",
            "fit_unit": "training_classes_only_per_session",
            "apply_to": "train_and_test",
        }),
        ("unit_conversion", "none", {
            "from": "V",
            "to": "uV",
            "reason": "stable_NICE_optimization_scale",
        }),
        version="2.0.0"),
    "nod-image-atm-v1": _p(
        "nod-image-atm-v1", "eeg_to_image",
        NOD_READ_CLEAN, NOD_EXCLUDE_EOG, NOD_EPOCH, NOD_BASELINE,
        NOD_UNIT_CONVERSION, NOD_CLASS_SPLIT, NOD_AGGREGATE, NOD_MNN,
        version="3.0.0"),
    "nod-image-reve-atm-v1": _p(
        "nod-image-reve-atm-v1", "eeg_to_image",
        NOD_READ_CLEAN, NOD_EXCLUDE_EOG, NOD_EPOCH, NOD_BASELINE,
        NOD_UNIT_CONVERSION, NOD_RS200, NOD_PAD_200,
        NOD_CLASS_SPLIT, NOD_AGGREGATE, NOD_MNN,
        version="2.0.0"),
    "nod-image-labram-atm-v1": _p(
        "nod-image-labram-atm-v1", "eeg_to_image",
        NOD_READ_CLEAN, NOD_EXCLUDE_EOG, NOD_EPOCH, NOD_BASELINE,
        NOD_UNIT_CONVERSION, NOD_RS200, NOD_PAD_200,
        NOD_CLASS_SPLIT, NOD_AGGREGATE, NOD_MNN,
        version="3.0.0"),
    "nod-image-luna-atm-v1": _p(
        "nod-image-luna-atm-v1", "eeg_to_image",
        NOD_READ_CLEAN, NOD_EXCLUDE_EOG, NOD_EPOCH, NOD_BASELINE,
        NOD_UNIT_CONVERSION, NOD_RS256, LUNA_ZSCORE, NOD_PAD_LUNA,
        NOD_CLASS_SPLIT, NOD_AGGREGATE, NOD_MNN,
        version="2.0.0"),





    "nod-image-nice-clean-v1": _p(
        "nod-image-nice-clean-v1", "eeg_to_image",
        NOD_READ_CLEAN, NOD_EXCLUDE_EOG, NOD_EPOCH, NOD_BASELINE,
        NOD_UNIT_CONVERSION, NOD_CLASS_SPLIT, NOD_AGGREGATE, NOD_MNN,
        version="1.0.0"),
    "nod-image-labram-nice-clean-v1": _p(
        "nod-image-labram-nice-clean-v1", "eeg_to_image",
        NOD_READ_CLEAN, NOD_EXCLUDE_EOG, NOD_EPOCH, NOD_BASELINE,
        NOD_UNIT_CONVERSION, NOD_RS200, NOD_PAD_200,
        NOD_CLASS_SPLIT, NOD_AGGREGATE, NOD_MNN,
        version="1.0.0"),
    "nod-image-reve-nice-clean-v1": _p(
        "nod-image-reve-nice-clean-v1", "eeg_to_image",
        NOD_READ_CLEAN, NOD_EXCLUDE_EOG, NOD_EPOCH, NOD_BASELINE,
        NOD_UNIT_CONVERSION, NOD_RS200, NOD_PAD_200,
        NOD_CLASS_SPLIT, NOD_AGGREGATE, NOD_MNN,
        version="1.0.0"),
    "nod-image-luna-nice-clean-v1": _p(
        "nod-image-luna-nice-clean-v1", "eeg_to_image",
        NOD_READ_CLEAN, NOD_EXCLUDE_EOG, NOD_EPOCH, NOD_BASELINE,
        NOD_UNIT_CONVERSION, NOD_RS256, LUNA_ZSCORE, NOD_PAD_LUNA,
        NOD_CLASS_SPLIT, NOD_AGGREGATE, NOD_MNN,
        version="1.0.0"),


    "grootswagers-image-nice-v1": _p(
        "grootswagers-image-nice-v1", "eeg_to_image",
        GROOTSWAGERS_READ, GROOTSWAGERS_FILTER, GROOTSWAGERS_RS250,
        GROOTSWAGERS_EPOCH, GROOTSWAGERS_STIMULUS_SPLIT,
        GROOTSWAGERS_AGGREGATE, GROOTSWAGERS_MNN, GROOTSWAGERS_UNITS,
        version="2.0.0"),
    "grootswagers-image-labram-nice-v1": _p(
        "grootswagers-image-labram-nice-v1", "eeg_to_image",
        GROOTSWAGERS_READ, GROOTSWAGERS_FILTER, GROOTSWAGERS_RS250,
        GROOTSWAGERS_EPOCH, GROOTSWAGERS_CROP_POST, GROOTSWAGERS_RS200,
        GROOTSWAGERS_STIMULUS_SPLIT, GROOTSWAGERS_AGGREGATE, GROOTSWAGERS_MNN,
        GROOTSWAGERS_UNITS, version="2.0.0"),
    "grootswagers-image-reve-nice-v1": _p(
        "grootswagers-image-reve-nice-v1", "eeg_to_image",
        GROOTSWAGERS_READ, GROOTSWAGERS_FILTER, GROOTSWAGERS_RS250,
        GROOTSWAGERS_EPOCH, GROOTSWAGERS_CROP_POST, GROOTSWAGERS_RS200,
        GROOTSWAGERS_STIMULUS_SPLIT, GROOTSWAGERS_AGGREGATE, GROOTSWAGERS_MNN,
        GROOTSWAGERS_UNITS, version="2.0.0"),
    "grootswagers-image-luna-nice-v1": _p(
        "grootswagers-image-luna-nice-v1", "eeg_to_image",
        GROOTSWAGERS_READ, GROOTSWAGERS_FILTER, GROOTSWAGERS_RS250,
        GROOTSWAGERS_EPOCH, GROOTSWAGERS_CROP_POST, GROOTSWAGERS_RS256,
        LUNA_ZSCORE, LUNA_PAD, GROOTSWAGERS_STIMULUS_SPLIT,
        GROOTSWAGERS_AGGREGATE, GROOTSWAGERS_MNN, GROOTSWAGERS_UNITS,
        version="2.0.0"),
    "grootswagers-image-atm-v1": _p(
        "grootswagers-image-atm-v1", "eeg_to_image",
        GROOTSWAGERS_READ, GROOTSWAGERS_FILTER, GROOTSWAGERS_RS250,
        GROOTSWAGERS_EPOCH, GROOTSWAGERS_STIMULUS_SPLIT,
        GROOTSWAGERS_AGGREGATE, GROOTSWAGERS_MNN, GROOTSWAGERS_UNITS,
        version="2.0.0"),
    "grootswagers-image-labram-atm-v1": _p(
        "grootswagers-image-labram-atm-v1", "eeg_to_image",
        GROOTSWAGERS_READ, GROOTSWAGERS_FILTER, GROOTSWAGERS_RS250,
        GROOTSWAGERS_EPOCH, GROOTSWAGERS_CROP_POST, GROOTSWAGERS_RS200,
        GROOTSWAGERS_STIMULUS_SPLIT, GROOTSWAGERS_AGGREGATE, GROOTSWAGERS_MNN,
        GROOTSWAGERS_UNITS, version="2.0.0"),
    "grootswagers-image-reve-atm-v1": _p(
        "grootswagers-image-reve-atm-v1", "eeg_to_image",
        GROOTSWAGERS_READ, GROOTSWAGERS_FILTER, GROOTSWAGERS_RS250,
        GROOTSWAGERS_EPOCH, GROOTSWAGERS_CROP_POST, GROOTSWAGERS_RS200,
        GROOTSWAGERS_STIMULUS_SPLIT, GROOTSWAGERS_AGGREGATE, GROOTSWAGERS_MNN,
        GROOTSWAGERS_UNITS, version="2.0.0"),
    "grootswagers-image-luna-atm-v1": _p(
        "grootswagers-image-luna-atm-v1", "eeg_to_image",
        GROOTSWAGERS_READ, GROOTSWAGERS_FILTER, GROOTSWAGERS_RS250,
        GROOTSWAGERS_EPOCH, GROOTSWAGERS_CROP_POST, GROOTSWAGERS_RS256,
        LUNA_ZSCORE, LUNA_PAD, GROOTSWAGERS_STIMULUS_SPLIT,
        GROOTSWAGERS_AGGREGATE, GROOTSWAGERS_MNN, GROOTSWAGERS_UNITS,
        version="2.0.0"),
    "grootswagers-image-classification-v1": _p(
        "grootswagers-image-classification-v1", "eeg_to_image",
        GROOTSWAGERS_READ, GROOTSWAGERS_FILTER, GROOTSWAGERS_RS250,
        GROOTSWAGERS_EPOCH, GROOTSWAGERS_STIMULUS_SPLIT,
        GROOTSWAGERS_AGGREGATE, GROOTSWAGERS_MNN, GROOTSWAGERS_UNITS,
        version="2.0.0"),
    "continuous-speech-text-v1": _p("continuous-speech-text-v1", "sentence_generation",
        READ_BV, RS250, ("align_stimulus", "none", {"source": "textgrid"}),
        ("epoch", "none", {"level": "sentence"})),
    "continuous-speech-word-v1": _p("continuous-speech-word-v1", "word_decoding",
        READ_BV, RS250, ("align_stimulus", "none", {"source": "textgrid"}),
        ("epoch", "none", {"level": "word", "duration_sec": 0.8})),
    "roamm-text-v1": _p("roamm-text-v1", "sentence_generation", READ_BV, RS250,
        ("align_stimulus", "none", {"source": "eye_tracking_fixation"}),
        ("epoch", "none", {"level": "sentence"})),
    "roamm-word-v1": _p("roamm-word-v1", "word_decoding", READ_BV, RS250,
        ("align_stimulus", "none", {"source": "eye_tracking_fixation"}),
        ("epoch", "none", {"level": "word", "duration_sec": 0.8})),
    "zuco-derived-features-v1": _p("zuco-derived-features-v1", "sentence_generation",
        ("read_matlab_features", "none", {"representation": "frequency_bands"}),
        ("per_word_zscore", "none", {"fit_unit": "individual_word"}),
        ("pad_or_truncate", "none", {"max_words": 56})),
    "speech-brain-reconstruction-v1": _p("speech-brain-reconstruction-v1", "speech_reconstruction",
        ("read_edf", "none", {"units": "uV"}), RS250,
        ("resample_audio_poly", "none", {"target_hz": 16000.0}),
        ("align_stimulus", "none", {"source": "events_tsv"})),
    "karaone-detection-v1": _p("karaone-detection-v1", "speech_detection",
        ("read_cnt", "none", {"units": "uV"}), RS250,
        ("epoch", "none", {"source": "speaking_inds"})),
    "brennan-eegnet-track-v1": _p("brennan-eegnet-track-v1", "speech_retrieval",
        ("read_fieldtrip", "none", {"units": "dataset_native"}),
        ("filter", "none", {"band_hz": [0.1, 75.0], "notch_hz": [50.0, 60.0]}),
        ("resample", "none", {"target_hz": 120.0}), ("epoch", "none", {"window_sec": [-0.5, 2.5]}),
        ("baseline", "none", {"interval_sec": [0.0, 0.2]}),
        ("robust_scale", "train", {"axis": "channel"}), ("clamp", "none", {"absolute": 20.0})),
    "brennan-labram-track-v1": _p("brennan-labram-track-v1", "speech_retrieval",
        ("read_fieldtrip", "none", {"units": "dataset_native"}),
        ("filter", "none", {"band_hz": [0.1, 75.0], "notch_hz": [50.0]}),
        ("resample", "none", {"target_hz": 200.0}), ("scale", "none", {"factor": 10000.0}),
        ("epoch", "none", {"window_sec": [-0.5, 2.5]})),
}





def _g2025_steps(band, encoder):
    filter_steps = ((G2025_FILTER_PAPER,) if band == "paper"
                    else (G2025_FILTER_WIDE, G2025_NOTCH))
    common = (G2025_READ, G2025_BAD_CHANNELS) + filter_steps + (G2025_REFERENCE,)
    tail = (G2025_BAD_SEGMENTS, G2025_RS250, G2025_EPOCH)
    if encoder == "nice":
        adapt = ()
    elif encoder == "luna":
        adapt = (G2025_CROP_POST, RS256, LUNA_ZSCORE, LUNA_PAD)
    else:
        adapt = (G2025_CROP_POST, RS200)
    return common + tail + adapt + (G2025_STIMULUS_SPLIT,
                                    G2025_STIMULUS_AGGREGATE,
                                    G2025_MNN, G2025_UNITS)


for _band in ("paper", "wide"):
    for _encoder in ("nice", "labram", "reve", "luna"):
        _pid = (f"grootswagers2025-image-nice-{_band}-v1" if _encoder == "nice"
                else f"grootswagers2025-image-{_encoder}-nice-{_band}-v1")
        PROFILES[_pid] = _p(_pid, "eeg_to_image", *_g2025_steps(_band, _encoder),
                            version="1.0.0")



_G2025_GEN_COMMON = ((G2025_READ, G2025_BAD_CHANNELS, G2025_FILTER_PAPER,
                      G2025_REFERENCE, G2025_BAD_SEGMENTS, G2025_RS250,
                      G2025_EPOCH))
_G2025_GEN_TAIL = (G2025_STIMULUS_SPLIT, G2025_STIMULUS_AGGREGATE,
                   G2025_MNN, G2025_UNITS)
for _encoder, _adapt in (("atm", ()), ("labram", (G2025_CROP_POST, RS200)),
                         ("reve", (G2025_CROP_POST, RS200)),
                         ("luna", (G2025_CROP_POST, RS256, LUNA_ZSCORE, LUNA_PAD))):
    _pid = (f"grootswagers2025-image-atm-paper-v1" if _encoder == "atm"
            else f"grootswagers2025-image-{_encoder}-atm-paper-v1")
    PROFILES[_pid] = _p(_pid, "eeg_to_image",
                        *(_G2025_GEN_COMMON + _adapt + _G2025_GEN_TAIL),
                        version="1.0.0")


PROFILES["grootswagers2025-image-classification-paper-v1"] = _p(
    "grootswagers2025-image-classification-paper-v1", "eeg_to_image",
    *(_G2025_GEN_COMMON + (G2025_STIMULUS_SPLIT, G2025_STIMULUS_AGGREGATE,
                            G2025_MNN, G2025_UNITS)), version="1.0.0")






from .profiles_video import PROFILES as _VIDEO_PROFILES

PROFILES.update({
    key: value for key, value in _VIDEO_PROFILES.items()
    if value.task_id == "video_generation"
})


from .profiles_text import PROFILES as _TEXT_PROFILES

PROFILES.update({
    key: value for key, value in _TEXT_PROFILES.items()
    if value.task_id == "sentence_generation"
})


def get_preprocessing_profile(profile_id):
    try:
        return PROFILES[profile_id]
    except KeyError as exc:
        raise KeyError(f"Unknown preprocessing profile {profile_id!r}") from exc
