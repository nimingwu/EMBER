"""Registry — central lookup for tasks, models, and their configurations."""

from __future__ import annotations

from typing import Any, Dict, List

from eeg2x import sources






_H5_SCHEMA_IMAGE = {
    "fields": ["data", "event_label", "event_object_number",
               "event_stim_number", "channel_names"],
    "attrs": ["dataset", "subject_id", "sampling_rate", "n_channels", "n_epochs"],
}

_H5_SCHEMA_VIDEO = {
    "fields": ["data", "event_concept", "event_caption", "channel_names"],
    "attrs": ["dataset", "subject_id", "sampling_rate", "n_channels", "n_epochs"],
}


def _image_generation_metrics() -> List[str]:
    """Image generation metric list, read from the image task contract.

    :mod:`eeg2x.tasks.image`'s ``TaskSpec`` is the authoritative definition.
    """
    from eeg2x.tasks.image import TASK_REGISTRY as IMAGE_TASK_REGISTRY
    spec = IMAGE_TASK_REGISTRY["image_generation"]
    return [spec.primary_metric, *spec.secondary_metrics]


def _sentence_generation_metrics() -> List[str]:
    """SemKey metrics for text generation, read from the metrics registry."""
    from eeg2x.metrics.semkey_metrics import default_metrics

    return sorted(default_metrics())

TASK_REGISTRY: Dict[str, Dict[str, Any]] = {
    "image_retrieval": {

        "h5_patterns": ["thingseeg_sub-??_test_epoched.h5",
                        "nod_*_test_epoched.h5",
                        "grootswagers_*_test_epoched.h5",
                        "grootswagers2025_*_test_epoched.h5"],
        "gt_type": "int",
        "default_metrics": ["top1_accuracy", "top5_accuracy", "map"],
        "h5_schema": _H5_SCHEMA_IMAGE,
        "pred_required": ["ranked_indices"],
    },
    "image_generation": {

        "h5_patterns": ["thingseeg_atm_sub-??_test_epoched.h5",
                        "grootswagers_atm_*_test_epoched.h5",
                        "grootswagers_labram_atm_*_test_epoched.h5",
                        "grootswagers_reve_atm_*_test_epoched.h5",
                        "grootswagers_luna_atm_*_test_epoched.h5",
                        "grootswagers2025_atm_*_test_epoched.h5",
                        "grootswagers2025_labram_atm_*_test_epoched.h5",
                        "grootswagers2025_reve_atm_*_test_epoched.h5",
                        "grootswagers2025_luna_atm_*_test_epoched.h5",
                        "nod_atm_sub-??_test_epoched.h5",
                        "nod_labram_atm_sub-??_test_epoched.h5",
                        "nod_reve_atm_sub-??_test_epoched.h5",
                        "nod_luna_atm_sub-??_test_epoched.h5"],
        "gt_type": "image_path",
        "default_metrics": _image_generation_metrics(),
        "h5_schema": _H5_SCHEMA_IMAGE,
        "pred_required": ["path", "data_ref"],
    },
    "concept_classification": {
        "h5_patterns": ["thingseeg_sub-??_test_epoched.h5",
                        "grootswagers_cls_*_test_epoched.h5",
                        "grootswagers2025_cls_*_test_epoched.h5",
                        "nod_*_test_epoched.h5"],
        "gt_type": "int",
        "default_metrics": ["top1_accuracy", "top5_accuracy"],
        "h5_schema": _H5_SCHEMA_IMAGE,
        "pred_required": ["predicted_concept"],
    },
    "video_generation": {



        "h5_patterns": ["seed_dv_*_epoched.h5", "ds005662_*_epoched.h5",
                        "ds008257_*_epoched.h5"],


        "gt_field": "gt_frames",
        "gt_type": "video_frames_ref",
        "default_metrics": [
            "video_2way_accuracy", "video_40way_accuracy",
            "frame_2way_accuracy", "frame_40way_accuracy", "video_ssim",
            "video_psnr", "video_hue_pcc",
        ],
        "h5_schema": _H5_SCHEMA_VIDEO,
        "pred_required": ["path"],
    },
    "sentence_generation": {


        "h5_patterns": ["roamm_*_sentences.h5", "speech_*_sentences.h5",
                        "zuco_*_sentences.h5",
                        "zuco1_glim_*_sentences.h5", "zuco1_labram_*_sentences.h5",
                        "zuco1_luna_*_sentences.h5", "zuco1_reve_*_sentences.h5",
                        "zuco2_glim_*_sentences.h5", "zuco2_labram_*_sentences.h5",
                        "zuco2_luna_*_sentences.h5", "zuco2_reve_*_sentences.h5",
                        "chisco_glim_*_sentences.h5", "chisco_labram_*_sentences.h5",
                        "chisco_luna_*_sentences.h5", "chisco_reve_*_sentences.h5",
                        "tmnred_glim_*_sentences.h5", "tmnred_labram_*_sentences.h5",
                        "tmnred_luna_*_sentences.h5", "tmnred_reve_*_sentences.h5"],
        "gt_field": "sentence_text",
        "gt_type": "str",
        "default_metrics": _sentence_generation_metrics(),
        "h5_schema": {
            "fields": ["data", "sentence_text", "channel_names"],
            "attrs": ["dataset", "subject_id", "sampling_rate",
                      "n_channels", "n_epochs"],
        },
        "pred_required": ["generated_text"],
    },
    "word_decoding": {
        "h5_patterns": ["speech_*_words.h5", "roamm_*_words.h5"],
        "gt_field": "word_text",
        "gt_type": "str",
        "default_metrics": ["wer"],
        "h5_schema": {
            "fields": ["data", "word_text", "channel_names"],
            "attrs": ["dataset", "subject_id", "sampling_rate",
                      "n_channels", "n_epochs"],
        },
        "pred_required": ["predicted_word"],
    },
    "speech_reconstruction": {
        "h5_patterns": ["speechbrain_*_epoched.h5", "karaone_*_epoched.h5"],
        "gt_field": "text",
        "gt_type": "str",
        "default_metrics": ["mcd", "stoi", "wer", "cer"],


        "h5_schema": {
            "fields": ["eeg", "text", "channel_names"],
            "attrs": ["dataset", "subject_id", "eeg_sampling_rate",
                      "n_channels", "n_epochs"],
        },
        "pred_required": ["path"],
    },
    "speech_detection": {
        "h5_patterns": ["karaone_*_epoched.h5"],
        "gt_field": "text",
        "gt_type": "str",
        "default_metrics": ["top1_accuracy"],


        "h5_schema": {
            "fields": ["eeg", "text", "channel_names"],
            "attrs": ["dataset", "subject_id", "eeg_sampling_rate",
                      "n_channels", "n_epochs"],
        },
        "pred_required": ["predicted_state"],
    },
    "speech_retrieval": {
        "h5_patterns": ["brennan2019_*_epoched.h5"],


        "gt_field": "word_order",
        "gt_type": "str",
        "default_metrics": [

            "speech_top1_accuracy", "speech_top5_accuracy",
            "speech_top10_accuracy", "speech_median_retrieval_rank",
            "speech_map",

            "speech_top1_accuracy_instance-agg",
            "speech_top5_accuracy_instance-agg",
            "speech_top10_accuracy_instance-agg",
            "speech_median_retrieval_rank_instance-agg",

            "speech_top1_accuracy_subject-agg-v2",
            "speech_top5_accuracy_subject-agg-v2",
            "speech_median_retrieval_rank_subject-agg-v2",

            "speech_top1_accuracy_subject-agg-v2_size250",
            "speech_top5_accuracy_subject-agg-v2_size250",
            "speech_median_retrieval_rank_subject-agg-v2_size250",
        ],
        "h5_schema": {
            "fields": ["data", "word_text", "word_order", "channel_names"],
            "attrs": ["dataset", "subject_id", "sampling_rate",
                      "n_channels", "n_epochs", "epoch_type"],
        },
        "pred_required": ["ranked_indices"],
    },
}


def get_task_config(task: str) -> Dict[str, Any]:
    if task not in TASK_REGISTRY:
        raise KeyError(
            f"Unknown task '{task}'. Available: {list(TASK_REGISTRY)}"
        )
    return TASK_REGISTRY[task]


def list_tasks() -> List[str]:
    return list(TASK_REGISTRY.keys())






MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {





    "atm_full": {
        "class_path": "model.atm.full_pipeline",
        "description": (
            "Complete ATM reconstruction: ATM-S encoder "
            "with the Diffusion Prior U-Net high-level branch plus the low-level "
            "and semantic branches"),
        "tasks": ["image_generation"],
        "runner": "run_rsvp_atm_seed2000.py --model atm_full",
        "preprocessing_profiles": {
            "image_generation": "thingseeg-image-atm-v1",
        },
    },





    "avde": {
        "class_path": "model.avde.pipeline",
        "description": (
            "AVDE reconstruction: contrastive LaBraM "
            "encoder plus an autoregressive next-scale-prediction VAR decoder "
            "with a frozen multi-scale VQ-VAE"),
        "tasks": ["image_generation"],
        "runner": "run_avde_seed2000.py",
        "default_encoder": "labram",
        "preprocessing_profiles": {


            "image_generation": "nod-image-labram-atm-v1",
        },
        "environment": "local AVDE environment",
    },




    "enigma": {
        "class_path": "model.enigma.pipeline",
        "description": (
            "ENIGMA reconstruction: spatio-temporal CNN "
            "with per-subject latent alignment and an MLP projector to CLIP "
            "ViT-H/14, decoded by SDXL-Turbo + IP-Adapter"),
        "tasks": ["image_generation"],
        "runner": "run_enigma_seed2000.py",
        "default_encoder": "enigma_cnn",
        "preprocessing_profiles": {

            "image_generation": "thingseeg-image-atm-v1",
        },
        "environment": "local conda environment",
    },
    "atm_s": {
        "class_path": "model.atm_benchmark.ATMBenchmarkModel",
        "description": (
            "ATM-S channel-wise iTransformer EEG encoder with the guided "
            "diffusion reconstruction pipeline"),
        "tasks": ["image_retrieval", "image_generation"],
        "runner": "run_atm_benchmark.py",
        "preprocessing_profiles": {
            "image_retrieval": "thingseeg-image-nice-v1",
            "image_generation": "thingseeg-image-atm-v1",
        },
    },
    "atm_reve": {
        "class_path": "model.atm_benchmark.ATMReveBenchmarkModel",
        "description": (
            "ATM CLIP-alignment and guided-diffusion pipeline with the "
            "pretrained REVE-base EEG encoder and official attention pooling"),
        "tasks": ["image_retrieval", "image_generation"],
        "runner": "run_atm_reve_benchmark.py",
        "default_encoder": "reve",
        "preprocessing_profiles": {
            "image_retrieval": "thingseeg-image-reve-nice-v1",
            "image_generation": "thingseeg-image-reve-atm-v1",
        },
        "pretrained_model_id": "brain-bzh/reve-base",
        "position_model_id": "brain-bzh/reve-positions",
    },
    "atm_luna": {
        "class_path": "model.atm_benchmark.ATMLunaBenchmarkModel",
        "description": (
            "ATM CLIP-alignment and guided-diffusion pipeline with the "
            "official pretrained LUNA-Base encoder, 3D electrode locations, "
            "and fine-tuning attention pooling"),
        "tasks": ["image_retrieval", "image_generation"],
        "runner": "run_atm_luna_benchmark.py",
        "default_encoder": "luna",
        "preprocessing_profiles": {
            "image_retrieval": "thingseeg-image-luna-nice-v1",
            "image_generation": "thingseeg-image-luna-atm-v1",
        },
        "pretrained_model_id": "PulpBio/LUNA",
        "pretrained_weight_filename": sources.encoder_checkpoint("luna")[
            "upstream_weight_filename"],
    },
    "text_baseline": {
        "class_path": "model.baseline_text.BaselineText",
        "description": "PCA(100) + LogisticRegression for EEG-to-Text",
    },
    "image_baseline": {
        "class_path": "model.baseline_image.BaselineImageClassify",
        "description": "PCA(100) + LogisticRegression for NOD-EEG concept classification",
    },
    "brain2image_vae": {
        "class_path": "model.brain2image.Brain2ImageVAE",
        "description": "LSTM encoder + VAE decoder for EEG-to-Image generation (Brain2Image, MM 2017)",
    },
    "brain2image_gan": {
        "class_path": "model.brain2image.Brain2ImageGAN",
        "description": "LSTM encoder + conditional GAN for EEG-to-Image generation (Brain2Image, MM 2017)",
    },
    "eegnet_retrieval": {
        "class_path": "model.eegnet_image.EEGNetRetrieval",
        "description": "EEGNet-8,2 + contrastive learning for zero-shot image retrieval (EEGNet, NICE, ATM)",
        "default_encoder": "eegnet",
    },
    "conformer_retrieval": {
        "class_path": "model.conformer_image.ConformerRetrieval",
        "description": "EEG-Conformer + contrastive learning for zero-shot image retrieval",
        "default_encoder": "conformer",
    },
    "nice_retrieval": {
        "class_path": "model.nice_image.NICERetrieval",
        "description": "NICE TSConv + contrastive learning for zero-shot image retrieval",
        "default_encoder": "tsconv",
    },
    "brain_translator": {
        "class_path": "model.brain_translator.BrainTranslatorModel",
        "description": "BrainTranslator: MTE + BART-large for open-vocabulary EEG-to-Text decoding",
    },
    "eegnet_speech_retrieval": {
        "class_path": "model.eegnet_speech.EEGNetSpeechRetrieval",
        "description": "EEGNet-8,2 + InfoNCE contrastive learning for word-level EEG-to-Speech retrieval (Brennan2019, wav2vec2-large-xlsr-53 embedding space)",
        "default_encoder": "eegnet",
    },
    "labram_speech_retrieval": {
        "class_path": "model.labram.LabramSpeechRetrieval",
        "description": "Pretrained LaBraM fine-tune + linear probe for word-level EEG-to-Speech retrieval",
        "default_encoder": "labram",
    },
}


def get_model_config(name: str) -> Dict[str, Any]:
    if name not in MODEL_REGISTRY:
        raise KeyError(
            f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[name]


def list_models() -> List[str]:
    return list(MODEL_REGISTRY.keys())
