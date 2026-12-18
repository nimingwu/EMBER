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







    "seed-dv-video-v1": _p("seed-dv-video-v1", "video_generation",
        ("read_seed_dv_numpy", "none",
         {"units": "dataset_native", "layout": "blocks_x_channels_x_samples",
          "n_blocks": 7, "clip_seconds": 2.0}),
        ("align_stimulus", "none",
         {"source": "block_concept_repeat_manifest", "fps": 3, "n_frames": 6}),
        ("epoch", "none",
         {"clip_seconds": 2.0, "n_windows": 7, "window_samples": 100,
          "stride_samples": 50})),
}





































SEED_DV_ENCODER_WINDOWS = {
    "eegnet": {"window_samples": 100, "stride_samples": 50, "n_windows": 7},
    "labram": {"window_samples": 200, "stride_samples": 100, "n_windows": 3},
    "reve": {"window_samples": 200, "stride_samples": 100, "n_windows": 3},
    "luna": {"window_samples": 240, "stride_samples": 120, "n_windows": 3},




    "eegvid_nice": {"window_samples": 400, "stride_samples": 400, "n_windows": 1},
}


SEED_DV_PREPROCESSED_ENCODERS = ("labram", "luna")


SEED_DV_ENCODER_CLIP = {"reve": 15.0}


SEED_DV_ENCODER_PROFILES = {
    "eegnet": "seed-dv-video-v1",
    "labram": "seed-dv-video-labram-v1",
    "reve": "seed-dv-video-reve-v1",
    "luna": "seed-dv-video-luna-v1",
    "eegvid_nice": "seed-dv-video-eegvid-nice-v1",
}


SEED_DV_ENCODER_RATE = {
    "eegnet": 200.0, "labram": 200.0, "reve": 200.0, "luna": 256.0,


    "eegvid_nice": 200.0,
}


SEED_DV_ENCODER_UNITS = {
    "eegnet": "dataset_native",
    "labram": "microvolt",
    "reve": "dataset_native",
    "luna": "dataset_native",
    "eegvid_nice": "dataset_native",
}


SEED_DV_ENCODER_MODEL_NORM = {
    encoder: ("none" if encoder in SEED_DV_PREPROCESSED_ENCODERS
              else "zscore_train_split")
    for encoder in SEED_DV_ENCODER_WINDOWS
}

_LABRAM_SCALE = 10000.0
_LUNA_TARGET_HZ = 256.0


def _seed_dv_window(*, encoder):
    """Return the ``epoch`` step of a SEED-DV encoder branch.

    The parameter keys match those of the base video profile, so the branch
    fingerprints share the same key set.
    """

    spec = SEED_DV_ENCODER_WINDOWS[encoder]
    return ("epoch", "none", {
        "clip_seconds": 2.0,
        "n_windows": spec["n_windows"],
        "window_samples": spec["window_samples"],
        "stride_samples": spec["stride_samples"],
    })


PROFILES["seed-dv-video-labram-v1"] = _p("seed-dv-video-labram-v1", "video_generation",
    ("read_seed_dv_numpy", "none",
     {"units": "microvolt", "layout": "blocks_x_channels_x_samples",
      "n_blocks": 7, "clip_seconds": 2.0}),


    ("scale", "none", {"factor": _LABRAM_SCALE, "from": "volts", "to": "microvolts",
                       "note": "LaBraM consumes uV/100; model standardisation disabled"}),
    ("align_stimulus", "none",
     {"source": "block_concept_repeat_manifest", "fps": 3, "n_frames": 6}),
    _seed_dv_window(encoder="labram"))

PROFILES["seed-dv-video-reve-v1"] = _p("seed-dv-video-reve-v1", "video_generation",
    ("read_seed_dv_numpy", "none",
     {"units": "dataset_native", "layout": "blocks_x_channels_x_samples",
      "n_blocks": 7, "clip_seconds": 2.0}),
    ("align_stimulus", "none",
     {"source": "block_concept_repeat_manifest", "fps": 3, "n_frames": 6}),
    _seed_dv_window(encoder="reve"),



    ("normalize_and_clip", "none",
     {"method": "zscore", "fit": "train_split", "implemented_in": "model",
      "clip": SEED_DV_ENCODER_CLIP["reve"]}))

PROFILES["seed-dv-video-luna-v1"] = _p("seed-dv-video-luna-v1", "video_generation",
    ("read_seed_dv_numpy", "none",
     {"units": "dataset_native", "layout": "blocks_x_channels_x_samples",
      "n_blocks": 7, "clip_seconds": 2.0}),

    ("resample", "none", {"target_hz": _LUNA_TARGET_HZ, "source_hz": 200.0,
                          "method": "resample_poly"}),
    ("align_stimulus", "none",
     {"source": "block_concept_repeat_manifest", "fps": 3, "n_frames": 6}),
    _seed_dv_window(encoder="luna"),
    ("per_channel_zscore", "none",
     {"axis": "time", "eps": 1e-8, "implemented_in": "model",
      "note": "LUNA's only input normalisation; stateless, so not a fitted step"}))


PROFILES["seed-dv-video-eegvid-nice-v1"] = _p("seed-dv-video-eegvid-nice-v1", "video_generation",
    ("read_seed_dv_numpy", "none",
     {"units": "dataset_native", "layout": "blocks_x_channels_x_samples",
      "n_blocks": 7, "clip_seconds": 2.0}),
    ("align_stimulus", "none",
     {"source": "block_concept_repeat_manifest", "fps": 3, "n_frames": 6}),
    _seed_dv_window(encoder="eegvid_nice"),


    ("normalize_and_clip", "none",
     {"method": "zscore", "fit": "train_split", "implemented_in": "model"}))


def get_seed_dv_encoder_profile(encoder):
    """Profile id for a SEED-DV video encoder; a ``KeyError`` names the options."""

    try:
        return SEED_DV_ENCODER_PROFILES[encoder]
    except KeyError as exc:
        raise KeyError(
            f"Unknown SEED-DV video encoder {encoder!r}; expected one of "
            f"{sorted(SEED_DV_ENCODER_PROFILES)}"
        ) from exc


def seed_dv_window_spec(encoder):
    """Return the window geometry declared by the branch's ``epoch`` step.

    The loader writes these values into the HDF5 so the model consumes the geometry
    the profile declares.
    """

    profile = get_preprocessing_profile(get_seed_dv_encoder_profile(encoder))
    for step in profile.steps:
        if step.name == "epoch":
            return {
                "window_samples": int(step.parameters["window_samples"]),
                "stride_samples": int(step.parameters["stride_samples"]),
                "n_windows": int(step.parameters["n_windows"]),
            }
    raise KeyError(f"profile {profile.profile_id!r} declares no 'epoch' step")

































DS005662_ENCODER_WINDOWS = {
    "eegnet": {"window_samples": 100, "stride_samples": 100, "n_windows": 2},
    "labram": {"window_samples": 200, "stride_samples": 200, "n_windows": 1},
    "reve": {"window_samples": 200, "stride_samples": 200, "n_windows": 1},
    "luna": {"window_samples": 240, "stride_samples": 240, "n_windows": 1},



    "eegvid_nice": {"window_samples": 200, "stride_samples": 200, "n_windows": 1},
}

DS005662_ENCODER_PROFILES = {
    "eegnet": "ds005662-video-eegnet-v1",
    "labram": "ds005662-video-labram-v1",
    "reve": "ds005662-video-reve-v1",
    "luna": "ds005662-video-luna-v1",
    "eegvid_nice": "ds005662-video-eegvid-nice-v1",
}







DS005662_PADDED_SAMPLES = {
    "eegnet": 200, "labram": 200, "reve": 200, "luna": 240,
    "eegvid_nice": 200,
}

DS005662_ENCODER_RATE = {
    "eegnet": 200.0, "labram": 200.0, "reve": 200.0, "luna": 256.0,
    "eegvid_nice": 200.0,
}



DS005662_ENCODER_UNITS = {
    "eegnet": "volt", "labram": "volt", "reve": "volt", "luna": "volt",
    "eegvid_nice": "volt",
}




DS005662_LABRAM_SCALE = 10000.0



DS005662_ENCODER_MODEL_NORM = {
    encoder: ("none" if encoder in ("labram", "luna") else "zscore_train_split")
    for encoder in DS005662_ENCODER_WINDOWS
}

DS005662_ENCODER_CLIP = {"reve": 15.0}



DS005662_BAND_HZ = (0.1, 100.0)
DS005662_NATIVE_SAMPLES = 180
DS005662_NATIVE_RATE = 200.0
DS005662_SOURCE_CHANNELS = 64

DS005662_N_FRAMES = 6
DS005662_FRAME_HEIGHT = 288
DS005662_FRAME_WIDTH = 512


def _ds005662_window(*, encoder):
    spec = DS005662_ENCODER_WINDOWS[encoder]
    return ("epoch", "none", {
        "clip_seconds": round(DS005662_PADDED_SAMPLES[encoder]
                              / DS005662_ENCODER_RATE[encoder], 6),
        "n_windows": spec["n_windows"],
        "window_samples": spec["window_samples"],
        "stride_samples": spec["stride_samples"],
    })


def _ds005662_profile(encoder):
    target = DS005662_ENCODER_RATE[encoder]
    steps = [
        ("read_mne_epochs", "none", {
            "units": "microvolt", "layout": "epochs_x_channels_x_samples",
            "native_samples": DS005662_NATIVE_SAMPLES,
            "native_rate_hz": DS005662_NATIVE_RATE,
        }),



        ("filter", "none", {
            "band_hz": list(DS005662_BAND_HZ),
            "applied_to": "released_epochs",
            "already_applied_by_source": True,
        }),
    ]
    if target != DS005662_NATIVE_RATE:
        steps.append(("resample", "none", {
            "target_hz": target, "source_hz": DS005662_NATIVE_RATE,
            "method": "resample_poly",
            "note": "applied before the pad so the patch length is exact",
        }))
    if encoder == "labram":
        steps.append(("scale", "none", {
            "factor": DS005662_LABRAM_SCALE, "from": "volts", "to": "microvolts",
            "note": "LaBraM consumes uV/100; model standardisation disabled",
        }))
    steps.append(("pad", "none", {
        "to_samples": DS005662_PADDED_SAMPLES[encoder],
        "where": "right", "value": 0.0,
        "reason": f"epoch is {DS005662_NATIVE_SAMPLES} samples; the encoder "
                  f"needs whole patches",
    }))
    steps.append(("align_stimulus", "none", {
        "source": "events_tsv_eventnumber", "variant": "base",
        "n_frames": DS005662_N_FRAMES,
    }))
    steps.append(_ds005662_window(encoder=encoder))
    if encoder == "reve":
        steps.append(("normalize_and_clip", "none", {
            "method": "zscore", "fit": "train_split", "implemented_in": "model",
            "clip": DS005662_ENCODER_CLIP["reve"],
        }))
    elif encoder == "luna":
        steps.append(("per_channel_zscore", "none", {
            "axis": "time", "eps": 1e-8, "implemented_in": "model",
        }))
    return _p(DS005662_ENCODER_PROFILES[encoder], "video_generation", *steps)


for _encoder in DS005662_ENCODER_WINDOWS:
    PROFILES[DS005662_ENCODER_PROFILES[_encoder]] = _ds005662_profile(_encoder)


def get_ds005662_encoder_profile(encoder):
    try:
        return DS005662_ENCODER_PROFILES[encoder]
    except KeyError as exc:
        raise KeyError(
            f"Unknown ds005662 encoder {encoder!r}; expected one of "
            f"{sorted(DS005662_ENCODER_PROFILES)}"
        ) from exc



























































EEG_VIDEO_ACTION_ENCODER_WINDOWS = {
    "eegnet": {"window_samples": 100, "stride_samples": 50, "n_windows": 7},
    "labram": {"window_samples": 200, "stride_samples": 100, "n_windows": 3},
    "reve": {"window_samples": 200, "stride_samples": 100, "n_windows": 3},
    "luna": {"window_samples": 240, "stride_samples": 120, "n_windows": 3},
    "eegvid_nice": {"window_samples": 400, "stride_samples": 400, "n_windows": 1},
}

EEG_VIDEO_ACTION_PREPROCESSED_ENCODERS = ("labram", "luna")

EEG_VIDEO_ACTION_ENCODER_PROFILES = {
    "eegnet": "eeg-video-action-video-eegnet-v1",
    "labram": "eeg-video-action-video-labram-v1",
    "reve": "eeg-video-action-video-reve-v1",
    "luna": "eeg-video-action-video-luna-v1",
    "eegvid_nice": "eeg-video-action-video-eegvid-nice-v1",
}

EEG_VIDEO_ACTION_ENCODER_RATE = {
    "eegnet": 200.0, "labram": 200.0, "reve": 200.0, "luna": 256.0,
    "eegvid_nice": 200.0,
}






EEG_VIDEO_ACTION_ENCODER_UNITS = {
    encoder: ("microvolt" if encoder == "labram" else "volt")
    for encoder in EEG_VIDEO_ACTION_ENCODER_WINDOWS
}

EEG_VIDEO_ACTION_ENCODER_MODEL_NORM = {
    encoder: ("none" if encoder in EEG_VIDEO_ACTION_PREPROCESSED_ENCODERS
              else "zscore_train_split")
    for encoder in EEG_VIDEO_ACTION_ENCODER_WINDOWS
}

EEG_VIDEO_ACTION_ENCODER_CLIP = {"reve": 15.0}

EEG_VIDEO_ACTION_LABRAM_SCALE = 10000.0

EEG_VIDEO_ACTION_NATIVE_RATE = 2048.0
EEG_VIDEO_ACTION_TARGET_RATE = 200.0
EEG_VIDEO_ACTION_SOURCE_CHANNELS = 68
EEG_VIDEO_ACTION_EEG_CHANNELS = 64
EEG_VIDEO_ACTION_EOG_CHANNELS = 4


EEG_VIDEO_ACTION_BAND_HZ = (0.1, 100.0)
EEG_VIDEO_ACTION_NOTCH_HZ = 50.0
EEG_VIDEO_ACTION_CLIP_SECONDS = 2.0
EEG_VIDEO_ACTION_N_FRAMES = 6
EEG_VIDEO_ACTION_FRAME_HEIGHT = 288
EEG_VIDEO_ACTION_FRAME_WIDTH = 512



EEG_VIDEO_ACTION_FRAME_RULE = "k * clip_seconds / n_frames, endpoint excluded"





EEG_VIDEO_ACTION_TEST_VIDEOS = ("05_Dance_2", "08_Magic_2")
EEG_VIDEO_ACTION_TRAIN_VIDEOS = (
    "01_Dance_1", "03_Acrob_1", "04_Magic_1", "06_Mime_2", "07_Acrob_2",
    "09_Dance_3", "12_Magic_3", "13_Dance_4", "14_Mime_3", "15_Dance_5",
    "16_Mime_6",
)


def _eeg_video_action_window(*, encoder):
    spec = EEG_VIDEO_ACTION_ENCODER_WINDOWS[encoder]
    return ("epoch", "none", {
        "clip_seconds": EEG_VIDEO_ACTION_CLIP_SECONDS,
        "n_windows": spec["n_windows"],
        "window_samples": spec["window_samples"],
        "stride_samples": spec["stride_samples"],
    })


def _eeg_video_action_profile(encoder):
    target = EEG_VIDEO_ACTION_ENCODER_RATE[encoder]
    steps = [
        ("read_eeglab", "none", {
            "units": "volt", "layout": "channels_x_samples",
            "source_channels": EEG_VIDEO_ACTION_SOURCE_CHANNELS,
            "eeg_channels": EEG_VIDEO_ACTION_EEG_CHANNELS,
            "native_rate_hz": EEG_VIDEO_ACTION_NATIVE_RATE,
        }),



        ("select_eeg_channels", "none", {
            "keep": "non-EXG", "dropped": EEG_VIDEO_ACTION_EOG_CHANNELS,
            "eog_regression": "none",
            "bad_channel_interpolation": "none",
            "note": "the release's README.txt lists potential bad channels per "
                    "subject; recorded in the HDF5, not interpolated",
        }),
        ("rereference", "none", {
            "scheme": "average", "applied_to": "continuous",
            "note": "the release's README asks for this by hand",
        }),


        ("filter", "none", {
            "band_hz": list(EEG_VIDEO_ACTION_BAND_HZ),
            "notch_hz": [EEG_VIDEO_ACTION_NOTCH_HZ],
            "applied_at_hz": EEG_VIDEO_ACTION_NATIVE_RATE,
            "note": "0.1-100 Hz; at the stored 200 Hz the 100 Hz corner is "
                    "Nyquist, so this is effectively a 0.1 Hz high-pass plus "
                    "the decimator's anti-aliasing (same as ds005662)",
        }),
    ]
    if target != EEG_VIDEO_ACTION_NATIVE_RATE:
        steps.append(("resample", "none", {
            "target_hz": target,
            "source_hz": EEG_VIDEO_ACTION_NATIVE_RATE,
            "method": "resample_poly",
        }))
    if encoder == "labram":
        steps.append(("scale", "none", {
            "factor": EEG_VIDEO_ACTION_LABRAM_SCALE,
            "from": "volts", "to": "microvolts",
            "note": "LaBraM consumes uV/100; model standardisation disabled",
        }))
    steps.append(("align_stimulus", "none", {
        "source": "zenodo_segment_table",
        "n_frames": EEG_VIDEO_ACTION_N_FRAMES,
        "frame_rule": EEG_VIDEO_ACTION_FRAME_RULE,
        "note": "clip = [start_sec, end_sec] of the local mp4, truncated to "
                "the EEG segment length",
    }))
    steps.append(_eeg_video_action_window(encoder=encoder))
    if encoder == "reve":
        steps.append(("normalize_and_clip", "none", {
            "method": "zscore", "fit": "train_split", "implemented_in": "model",
            "clip": EEG_VIDEO_ACTION_ENCODER_CLIP["reve"],
        }))
    elif encoder == "luna":
        steps.append(("per_channel_zscore", "none", {
            "axis": "time", "eps": 1e-8, "implemented_in": "model",
        }))
    return _p(EEG_VIDEO_ACTION_ENCODER_PROFILES[encoder], "video_generation",
              *steps)


for _encoder in EEG_VIDEO_ACTION_ENCODER_WINDOWS:
    PROFILES[EEG_VIDEO_ACTION_ENCODER_PROFILES[_encoder]] = \
        _eeg_video_action_profile(_encoder)


def get_eeg_video_action_encoder_profile(encoder):
    try:
        return EEG_VIDEO_ACTION_ENCODER_PROFILES[encoder]
    except KeyError as exc:
        raise KeyError(
            f"Unknown EEG-Video-Action encoder {encoder!r}; expected one of "
            f"{sorted(EEG_VIDEO_ACTION_ENCODER_PROFILES)}"
        ) from exc
















































DS008257_DATASET_ID = "ds008257"
DS008257_NATIVE_RATE = 500.0
DS008257_TARGET_RATE = 200.0
DS008257_SOURCE_CHANNELS = 127

DS008257_SOURCE_BAND_HZ = (0.1, 40.0)
DS008257_SOURCE_REFERENCE = "Fz"


DS008257_WINDOW_START_SEC = 0.5
DS008257_WINDOW_STOP_SEC = 2.5
DS008257_CLIP_SECONDS = DS008257_WINDOW_STOP_SEC - DS008257_WINDOW_START_SEC
DS008257_N_FRAMES = 6
DS008257_FRAME_HEIGHT = 288
DS008257_FRAME_WIDTH = 512
DS008257_STIMULUS_SECONDS = 3.0

DS008257_TEST_ID_MIN = 1001














DS008257_LABRAM_CHANNELS = (
    "Fp1", "F3", "F7", "FT9", "FC5", "FC1", "C3", "T7",
    "TP9", "CP5", "CP1", "Pz", "P3", "P7", "O1", "Oz",
    "O2", "P4", "P8", "TP10", "CP6", "CP2", "Cz", "C4",
    "T8", "FT10", "FC6", "FC2", "F4", "F8", "Fp2", "AF7",
    "AF3", "AFz", "F1", "F5", "FT7", "FC3", "FCz", "C1",
    "C5", "TP7", "CP3", "P1", "P5", "PO7", "PO3", "POz",
    "PO4", "PO8", "P6", "P2", "CPz", "CP4", "TP8", "C6",
    "C2", "FC4", "FT8", "F6", "F2", "AF4", "AF8", "F9",
    "P9", "PO9", "O9", "O10", "PO10", "P10", "TPP8h", "F10",
    "FTT9h", "TTP7h", "TPP9h", "TPP10h", "FTT10h",
)





DS008257_ENCODER_WINDOWS = {
    "eegnet": {"window_samples": 100, "stride_samples": 50, "n_windows": 7},
    "labram": {"window_samples": 200, "stride_samples": 100, "n_windows": 3},
    "reve": {"window_samples": 200, "stride_samples": 100, "n_windows": 3},
    "luna": {"window_samples": 240, "stride_samples": 120, "n_windows": 3},
    "eegvid_nice": {"window_samples": 400, "stride_samples": 400, "n_windows": 1},
}

DS008257_PREPROCESSED_ENCODERS = ("labram", "luna")

DS008257_ENCODER_PROFILES = {
    "eegnet": "ds008257-video-eegnet-v1",
    "labram": "ds008257-video-labram-v1",
    "reve": "ds008257-video-reve-v1",
    "luna": "ds008257-video-luna-v1",
    "eegvid_nice": "ds008257-video-eegvid-nice-v1",
}

DS008257_ENCODER_RATE = {
    "eegnet": 200.0, "labram": 200.0, "reve": 200.0, "luna": 256.0,
    "eegvid_nice": 200.0,
}




DS008257_ENCODER_UNITS = {
    encoder: ("microvolt" if encoder == "labram" else "volt")
    for encoder in DS008257_ENCODER_WINDOWS
}

DS008257_ENCODER_MODEL_NORM = {
    encoder: ("none" if encoder in DS008257_PREPROCESSED_ENCODERS
              else "zscore_train_split")
    for encoder in DS008257_ENCODER_WINDOWS
}

DS008257_ENCODER_CLIP = {"reve": 15.0}
DS008257_LABRAM_SCALE = 10000.0


def _ds008257_window(*, encoder):
    spec = DS008257_ENCODER_WINDOWS[encoder]
    return ("epoch", "none", {
        "clip_seconds": DS008257_CLIP_SECONDS,
        "n_windows": spec["n_windows"],
        "window_samples": spec["window_samples"],
        "stride_samples": spec["stride_samples"],
    })


def _ds008257_profile(encoder):
    target = DS008257_ENCODER_RATE[encoder]
    steps = []
    if encoder == "labram":

        steps.append(("select_encoder_channels", "none", {
            "keep": "channels_LaBraM_can_place",
            "n_channels": len(DS008257_LABRAM_CHANNELS),
            "dropped": DS008257_SOURCE_CHANNELS - len(DS008257_LABRAM_CHANNELS),
            "channels": list(DS008257_LABRAM_CHANNELS),
            "reason": "LaBraM's positional table is a fixed 136-slot 10-20 set "
                      "that does not contain 50 of EMD's extended 10-05 names, "
                      "and the slots are baked into the released weights",
        }))
    steps += [
        ("read_eeg_moments_h5", "none", {
            "units": "volt", "layout": "trials_x_channels_x_times",
            "source_channels": DS008257_SOURCE_CHANNELS,
            "native_rate_hz": DS008257_NATIVE_RATE,
            "reference": DS008257_SOURCE_REFERENCE,
            "baseline_corrected": True,
            "source_band_hz": list(DS008257_SOURCE_BAND_HZ),
            "note": "the release is already epoched; no alignment step exists "
                    "for this dataset",
        }),



        ("filter", "none", {
            "band_hz": list(DS008257_SOURCE_BAND_HZ),
            "already_applied_by_source": True,
            "reapplied_by_benchmark": False,
            "note": "0.1-40 Hz is the publisher's own filter (paper Methods); "
                    "the branch declares it and adds none of its own",
        }),
        ("select_window", "none", {
            "start_sec": DS008257_WINDOW_START_SEC,
            "stop_sec": DS008257_WINDOW_STOP_SEC,
            "clip_seconds": DS008257_CLIP_SECONDS,
            "relative_to": "stimulus_onset",
            "source_samples": int(DS008257_CLIP_SECONDS * DS008257_NATIVE_RATE),
            "note": "middle two seconds of a three-second stimulus",
        }),
    ]
    if target != DS008257_NATIVE_RATE:
        steps.append(("resample", "none", {
            "target_hz": target,
            "source_hz": DS008257_NATIVE_RATE,
            "method": "resample_poly",
            "note": "500 -> 200 Hz turns the 2 s window into 400 samples, the "
                    "geometry every encoder branch already uses",
        }))
    if encoder == "labram":
        steps.append(("scale", "none", {
            "factor": DS008257_LABRAM_SCALE, "from": "volts", "to": "microvolts",
            "note": "LaBraM consumes uV/100; model standardisation disabled",
        }))
    steps.append(("align_stimulus", "none", {
        "source": "released_stimulus_id",
        "n_frames": DS008257_N_FRAMES,
        "frame_rule": "round((window_start + k * clip / n_frames) * n_frames "
                      "/ stimulus_seconds)",
        "note": "the release carries a stimulus_id per trial; the keyframes are "
                "decoded from that stimulus's mp4",
    }))
    steps.append(_ds008257_window(encoder=encoder))
    if encoder == "reve":
        steps.append(("normalize_and_clip", "none", {
            "method": "zscore", "fit": "train_split", "implemented_in": "model",
            "clip": DS008257_ENCODER_CLIP["reve"],
        }))
    elif encoder == "luna":
        steps.append(("per_channel_zscore", "none", {
            "axis": "time", "eps": 1e-8, "implemented_in": "model",
        }))
    return _p(DS008257_ENCODER_PROFILES[encoder], "video_generation", *steps)


for _encoder in DS008257_ENCODER_WINDOWS:
    PROFILES[DS008257_ENCODER_PROFILES[_encoder]] = _ds008257_profile(_encoder)


def get_ds008257_encoder_profile(encoder):
    try:
        return DS008257_ENCODER_PROFILES[encoder]
    except KeyError as exc:
        raise KeyError(
            f"Unknown ds008257 encoder {encoder!r}; expected one of "
            f"{sorted(DS008257_ENCODER_PROFILES)}"
        ) from exc


def get_preprocessing_profile(profile_id):
    try:
        return PROFILES[profile_id]
    except KeyError as exc:
        raise KeyError(f"Unknown preprocessing profile {profile_id!r}") from exc
