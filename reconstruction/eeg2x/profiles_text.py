"""Versioned, model-independent preprocessing profiles."""
from __future__ import annotations

from eeg2x.protocol import PreprocessingProfile, ProcessingStep


def _p(profile_id, task_id, *steps):
    return PreprocessingProfile(
        profile_id=profile_id, task_id=task_id,
        steps=tuple(ProcessingStep(name=n, fit_scope=s, parameters=v)
                    for n, s, v in steps),
    )


READ_BV = ("read_brainvision", "none", {"type": "eeg", "units": "uV"})
RS250 = ("resample_poly", "none", {"target_hz": 250.0})
IMAGE_EPOCH = ("epoch", "none", {"t_pre_sec": 0.0, "t_post_sec": 1.0})
MNN = ("mnn_whiten", "train", {
    "covariance": "ledoit_wolf", "output_units": "dimensionless_whitened"})

PROFILES = {
    "thingseeg-image-nice-v1": _p("thingseeg-image-nice-v1", "eeg_to_image",
        ("read_osf_numpy", "none", {}), RS250, IMAGE_EPOCH, MNN),
    "nod-image-nice-v1": _p("nod-image-nice-v1", "eeg_to_image",
        ("read_eeglab", "none", {}), RS250, IMAGE_EPOCH, MNN),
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




    "zuco1-glim-raw-v1": _p("zuco1-glim-raw-v1", "sentence_generation",
        ("read_derived_glim_dataframe", "none", {
            "source_sampling_hz": 128.0, "source_channels": 128,
            "source_representation": "raw_sentence_eeg"}),
        ("pad_or_truncate", "none", {"samples": 1280}),
        ("null_prompt", "none", {"task": True, "dataset": True,
                                   "subject": True})),
    "zuco1-labram-raw-v1": _p("zuco1-labram-raw-v1", "sentence_generation",
        ("read_derived_glim_dataframe", "none", {
            "source_sampling_hz": 128.0, "source_channels": 128,
            "source_representation": "raw_sentence_eeg"}),
        ("resample_poly", "none", {"target_hz": 200.0,
                                     "anti_alias": True}),
        ("pad_or_truncate", "none", {"samples": 2000}),
        ("null_prompt", "none", {"task": True, "dataset": True,
                                   "subject": True})),
    "zuco1-luna-raw-v1": _p("zuco1-luna-raw-v1", "sentence_generation",
        ("read_derived_glim_dataframe", "none", {
            "source_sampling_hz": 128.0, "source_channels": 128,
            "source_representation": "raw_sentence_eeg"}),
        ("resample_poly", "none", {"target_hz": 256.0,
                                     "anti_alias": True}),
        ("pad_or_truncate", "none", {"samples": 2560}),
        ("null_prompt", "none", {"task": True, "dataset": True,
                                   "subject": True})),
    "zuco1-reve-raw-v1": _p("zuco1-reve-raw-v1", "sentence_generation",
        ("read_derived_glim_dataframe", "none", {
            "source_sampling_hz": 128.0, "source_channels": 128,
            "source_representation": "raw_sentence_eeg"}),
        ("resample_poly", "none", {"target_hz": 200.0,
                                     "anti_alias": True}),
        ("pad_or_truncate", "none", {"samples": 2000}),
        ("null_prompt", "none", {"task": True, "dataset": True,
                                   "subject": True})),





    "zuco2-glim-raw-v1": _p("zuco2-glim-raw-v1", "sentence_generation",
        ("read_derived_glim_dataframe", "none", {
            "source_sampling_hz": 128.0, "source_channels": 128,
            "source_representation": "raw_sentence_eeg"}),
        ("pad_or_truncate", "none", {"samples": 1280}),
        ("null_prompt", "none", {"task": True, "dataset": True,
                                   "subject": True})),
    "zuco2-labram-raw-v1": _p("zuco2-labram-raw-v1", "sentence_generation",
        ("read_derived_glim_dataframe", "none", {
            "source_sampling_hz": 128.0, "source_channels": 128,
            "source_representation": "raw_sentence_eeg"}),
        ("resample_poly", "none", {"target_hz": 200.0,
                                     "anti_alias": True}),
        ("pad_or_truncate", "none", {"samples": 2000}),
        ("null_prompt", "none", {"task": True, "dataset": True,
                                   "subject": True})),
    "zuco2-luna-raw-v1": _p("zuco2-luna-raw-v1", "sentence_generation",
        ("read_derived_glim_dataframe", "none", {
            "source_sampling_hz": 128.0, "source_channels": 128,
            "source_representation": "raw_sentence_eeg"}),
        ("resample_poly", "none", {"target_hz": 256.0,
                                     "anti_alias": True}),
        ("pad_or_truncate", "none", {"samples": 2560}),
        ("null_prompt", "none", {"task": True, "dataset": True,
                                   "subject": True})),
    "zuco2-reve-raw-v1": _p("zuco2-reve-raw-v1", "sentence_generation",
        ("read_derived_glim_dataframe", "none", {
            "source_sampling_hz": 128.0, "source_channels": 128,
            "source_representation": "raw_sentence_eeg"}),
        ("resample_poly", "none", {"target_hz": 200.0,
                                     "anti_alias": True}),
        ("pad_or_truncate", "none", {"samples": 2000}),
        ("null_prompt", "none", {"task": True, "dataset": True,
                                   "subject": True})),























    "chisco-glim-raw-v1": _p("chisco-glim-raw-v1", "sentence_generation",
        ("read_chisco_derivative", "none", {
            "source": "derivatives/preprocessed_pkl", "phase": "imagine",
            "source_sampling_hz": 500.0, "source_channels": 125,
            "eeg_channels": 122,
            "inherited_highpass_hz": 1.0, "inherited_lowpass_hz": 250.0,
            "note": "dataset's own PREP/AutoReject/ICA output, not re-applied"}),
        ("lowpass", "none", {"h_freq": 100.0, "method": "fir_zero_phase"}),
        ("select_eeg", "none", {"keep": "eeg_only",
                                 "drop": ["VEO", "HEO", "Trigger"]}),
        ("resample_poly", "none", {"target_hz": 128.0, "anti_alias": True}),
        ("pad_or_truncate", "none", {"samples": 1280}),
        ("null_prompt", "none", {"task": True, "dataset": True,
                                   "subject": True})),
    "chisco-luna-raw-v1": _p("chisco-luna-raw-v1", "sentence_generation",
        ("read_chisco_derivative", "none", {
            "source": "derivatives/preprocessed_pkl", "phase": "imagine",
            "source_sampling_hz": 500.0, "source_channels": 125,
            "eeg_channels": 122,
            "inherited_highpass_hz": 1.0, "inherited_lowpass_hz": 250.0,
            "note": "dataset's own PREP/AutoReject/ICA output, not re-applied"}),
        ("lowpass", "none", {"h_freq": 100.0, "method": "fir_zero_phase"}),
        ("select_eeg", "none", {"keep": "eeg_only",
                                 "drop": ["VEO", "HEO", "Trigger"]}),
        ("resample_poly", "none", {"target_hz": 256.0, "anti_alias": True}),
        ("pad_or_truncate", "none", {"samples": 2560}),
        ("null_prompt", "none", {"task": True, "dataset": True,
                                   "subject": True})),
    "chisco-labram-raw-v1": _p("chisco-labram-raw-v1", "sentence_generation",
        ("read_chisco_derivative", "none", {
            "source": "derivatives/preprocessed_pkl", "phase": "imagine",
            "source_sampling_hz": 500.0, "source_channels": 125,
            "eeg_channels": 122,
            "inherited_highpass_hz": 1.0, "inherited_lowpass_hz": 250.0,
            "note": "dataset's own PREP/AutoReject/ICA output, not re-applied"}),
        ("lowpass", "none", {"h_freq": 100.0, "method": "fir_zero_phase"}),
        ("select_eeg", "none", {"keep": "eeg_only",
                                 "drop": ["VEO", "HEO", "Trigger"]}),
        ("resample_poly", "none", {"target_hz": 200.0, "anti_alias": True}),
        ("pad_or_truncate", "none", {"samples": 2000}),
        ("null_prompt", "none", {"task": True, "dataset": True,
                                   "subject": True})),
    "chisco-reve-raw-v1": _p("chisco-reve-raw-v1", "sentence_generation",
        ("read_chisco_derivative", "none", {
            "source": "derivatives/preprocessed_pkl", "phase": "imagine",
            "source_sampling_hz": 500.0, "source_channels": 125,
            "eeg_channels": 122,
            "inherited_highpass_hz": 1.0, "inherited_lowpass_hz": 250.0,
            "note": "dataset's own PREP/AutoReject/ICA output, not re-applied"}),
        ("lowpass", "none", {"h_freq": 100.0, "method": "fir_zero_phase"}),
        ("select_eeg", "none", {"keep": "eeg_only",
                                 "drop": ["VEO", "HEO", "Trigger"]}),
        ("resample_poly", "none", {"target_hz": 200.0, "anti_alias": True}),
        ("pad_or_truncate", "none", {"samples": 2000}),
        ("null_prompt", "none", {"task": True, "dataset": True,
                                   "subject": True})),

































    "chisco2-glim-raw-v1": _p("chisco2-glim-raw-v1", "sentence_generation",
        ("read_chisco2_derivative", "none", {
            "source": "seed2000_source/chisco2_eeg_500hz.df",
            "phase": "imagine", "source_sampling_hz": 500.0,
            "source_channels": 122,
            "note": "PREP/Autoreject/EOG-regression/ICA applied upstream by "
                    "preprocess_chisco2_seed2000.py, not re-applied here"}),
        ("select_eeg", "none", {"keep": "eeg_only",
                                 "drop": ["VEO", "HEO", "Trigger"]}),
        ("resample_poly", "none", {"target_hz": 128.0, "anti_alias": True}),
        ("pad_or_truncate", "none", {"samples": 1280}),
        ("null_prompt", "none", {"task": True, "dataset": True,
                                   "subject": True})),
    "chisco2-luna-raw-v1": _p("chisco2-luna-raw-v1", "sentence_generation",
        ("read_chisco2_derivative", "none", {
            "source": "seed2000_source/chisco2_eeg_500hz.df",
            "phase": "imagine", "source_sampling_hz": 500.0,
            "source_channels": 122,
            "note": "PREP/Autoreject/EOG-regression/ICA applied upstream by "
                    "preprocess_chisco2_seed2000.py, not re-applied here"}),
        ("select_eeg", "none", {"keep": "eeg_only",
                                 "drop": ["VEO", "HEO", "Trigger"]}),
        ("resample_poly", "none", {"target_hz": 256.0, "anti_alias": True}),
        ("pad_or_truncate", "none", {"samples": 2560}),
        ("null_prompt", "none", {"task": True, "dataset": True,
                                   "subject": True})),
    "chisco2-labram-raw-v1": _p("chisco2-labram-raw-v1", "sentence_generation",
        ("read_chisco2_derivative", "none", {
            "source": "seed2000_source/chisco2_eeg_500hz.df",
            "phase": "imagine", "source_sampling_hz": 500.0,
            "source_channels": 122,
            "note": "PREP/Autoreject/EOG-regression/ICA applied upstream by "
                    "preprocess_chisco2_seed2000.py, not re-applied here"}),
        ("select_eeg", "none", {"keep": "eeg_only",
                                 "drop": ["VEO", "HEO", "Trigger"]}),
        ("resample_poly", "none", {"target_hz": 200.0, "anti_alias": True}),
        ("pad_or_truncate", "none", {"samples": 2000}),
        ("null_prompt", "none", {"task": True, "dataset": True,
                                   "subject": True})),
    "chisco2-reve-raw-v1": _p("chisco2-reve-raw-v1", "sentence_generation",
        ("read_chisco2_derivative", "none", {
            "source": "seed2000_source/chisco2_eeg_500hz.df",
            "phase": "imagine", "source_sampling_hz": 500.0,
            "source_channels": 122,
            "note": "PREP/Autoreject/EOG-regression/ICA applied upstream by "
                    "preprocess_chisco2_seed2000.py, not re-applied here"}),
        ("select_eeg", "none", {"keep": "eeg_only",
                                 "drop": ["VEO", "HEO", "Trigger"]}),
        ("resample_poly", "none", {"target_hz": 200.0, "anti_alias": True}),
        ("pad_or_truncate", "none", {"samples": 2000}),
        ("null_prompt", "none", {"task": True, "dataset": True,
                                   "subject": True})),
































    "tmnred-glim-raw-v1": _p("tmnred-glim-raw-v1", "sentence_generation",
        ("read_tmnred_derivative", "none", {
            "source": "seed2000_source/tmnred_eeg_200hz.df",
            "source_sampling_hz": 200.0, "source_channels": 30,
            "n_channels_out": 32,
            "note": "bad channels + average reference + 0.5-80 Hz + ICA applied "
                    "upstream by preprocess_tmnred_seed2000.py; 30 -> 32 zero "
                    "padding because GLIM's num_heads must divide n_channels"}),
        ("select_eeg", "none", {"keep": "eeg_only"}),
        ("resample_poly", "none", {"target_hz": 128.0, "anti_alias": True}),
        ("pad_or_truncate", "none", {"samples": 1280}),
        ("null_prompt", "none", {"task": True, "dataset": True,
                                   "subject": True})),
    "tmnred-luna-raw-v1": _p("tmnred-luna-raw-v1", "sentence_generation",
        ("read_tmnred_derivative", "none", {
            "source": "seed2000_source/tmnred_eeg_200hz.df",
            "source_sampling_hz": 200.0, "source_channels": 30,
            "n_channels_out": 30,
            "note": "real 30 channels, no padding; LUNA is channel-count "
                    "agnostic via _fixed_positions(c, ...)"}),
        ("select_eeg", "none", {"keep": "eeg_only"}),
        ("resample_poly", "none", {"target_hz": 256.0, "anti_alias": True}),
        ("pad_or_truncate", "none", {"samples": 2560}),
        ("null_prompt", "none", {"task": True, "dataset": True,
                                   "subject": True})),
    "tmnred-labram-raw-v1": _p("tmnred-labram-raw-v1", "sentence_generation",
        ("read_tmnred_derivative", "none", {
            "source": "seed2000_source/tmnred_eeg_200hz.df",
            "source_sampling_hz": 200.0, "source_channels": 30,
            "n_channels_out": 30,
            "note": "real 30 channels, no padding; LaBraM selects 30 of its 128 "
                    "pretrained position embeddings via input_chans"}),
        ("select_eeg", "none", {"keep": "eeg_only"}),
        ("resample_poly", "none", {"target_hz": 200.0, "anti_alias": True}),
        ("pad_or_truncate", "none", {"samples": 2000}),
        ("null_prompt", "none", {"task": True, "dataset": True,
                                   "subject": True})),
    "tmnred-reve-raw-v1": _p("tmnred-reve-raw-v1", "sentence_generation",
        ("read_tmnred_derivative", "none", {
            "source": "seed2000_source/tmnred_eeg_200hz.df",
            "source_sampling_hz": 200.0, "source_channels": 30,
            "n_channels_out": 30,
            "note": "real 30 channels, no padding; REVE is channel-count "
                    "agnostic via _fixed_positions(c, ...)"}),
        ("select_eeg", "none", {"keep": "eeg_only"}),
        ("resample_poly", "none", {"target_hz": 200.0, "anti_alias": True}),
        ("pad_or_truncate", "none", {"samples": 2000}),
        ("null_prompt", "none", {"task": True, "dataset": True,
                                   "subject": True})),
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


def get_preprocessing_profile(profile_id):
    try:
        return PROFILES[profile_id]
    except KeyError as exc:
        raise KeyError(f"Unknown preprocessing profile {profile_id!r}") from exc
