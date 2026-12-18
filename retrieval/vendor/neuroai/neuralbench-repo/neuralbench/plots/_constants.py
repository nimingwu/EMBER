# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared constants for benchmark plotting and analysis.

Display-name mappings, metric metadata, model metadata, and ordered
model-group lists used across multiple plotting modules.

Per-model metadata (parameter count, publication year, pretraining overlap,
display ordering, ...) is sourced from
:mod:`neuralbench.plots._models` (``MODELS: list[ModelEntry]``), which is the
single source of truth shared with the parameter-counting and table-generation
scripts under ``brainai-repo/brainai/bench/scripts/``. Backbone parameter
counts in :data:`MODEL_PARAMS` are loaded from
``neuralbench/plots/model_params.json``; re-run
``count_model_params.py`` after any model-kwargs change to refresh the cache.
"""

from __future__ import annotations

import typing as tp

from neuralbench.plots._models import MODELS, load_param_counts











_NON_REGISTRY_DISPLAY_NAMES: dict[str, str] = {
    "DummyPredictor": "Dummy",
    "Chance": "Chance",
    "SimpleConv": "SimpleConv",
    "NtLuna": "LUNA (base)",








    "feature_based": "Handcrafted",
    "xdawn_ts_lr": "Xdawn+TS+LR",
    "cov_ts_lr": "TS+LR",
    "cov_ts_ridge": "TS+Ridge",
}

MODEL_DISPLAY_NAMES: dict[str, str] = {
    **{m.config_name: m.name for m in MODELS if m.config_name is not None},
    **_NON_REGISTRY_DISPLAY_NAMES,
}

METRIC_DISPLAY_NAMES: dict[str, str] = {
    "test/bal_acc": "Balanced accuracy",
    "test/f1_score_macro": "F1 score (macro)",
    "test/pearsonr": "Pearson R",
    "test/rmse": "RMSE",
    "test/bmae": "Binned MAE (s)",
    "test/CER": "Character error rate (%)",
    "test/full_retrieval/top5_acc_subject-agg": "Top-5 accuracy (per-subject)",
}

METRIC_HIGHER_IS_BETTER: dict[str, bool] = {
    "test/bal_acc": True,
    "test/f1_score_macro": True,
    "test/pearsonr": True,
    "test/rmse": False,
    "test/bmae": False,
    "test/CER": False,
    "test/full_retrieval/top5_acc_subject-agg": True,
}

METRIC_PERFECT_SCORE: dict[str, float] = {
    "test/bal_acc": 100.0,
    "test/f1_score_macro": 1.0,
    "test/pearsonr": 1.0,
    "test/rmse": 0.0,
    "test/bmae": 0.0,
    "test/CER": 0.0,
    "test/full_retrieval/top5_acc_subject-agg": 100.0,
}

TASK_DISPLAY_NAMES: dict[str, str] = {
    "motor_imagery": "Motor imagery",
    "motor_execution": "Motor execution",
    "p3": "P300",
    "cvep": "c-VEP",
    "ssvep": "SSVEP",
    "ern": "ERN",
    "lrp": "LRP",
    "n170": "N170",
    "n2pc": "N2pc",
    "n400": "N400",
    "mismatch_negativity": "MMN",
    "audiovisual_stimulus": "Audiovisual",
    "dementia_diagnosis": "Dementia",
    "depression_diagnosis": "Depression",
    "parkinsons_diagnosis": "Parkinson's",
    "schizophrenia_diagnosis": "Schizophrenia",
    "clinical_event": "Clinical event",
    "mental_arithmetic": "Mental arith.",
    "mental_imagery": "Mental imagery",
    "mental_workload": "Workload",
    "sleep_stage": "Sleep stage",
    "sleep_arousal": "Sleep arousal",
    "sleep_onset": "Sleep onset",
    "reaction_time": "Reaction time",
}















PRETRAINING_OVERLAP: dict[str, set[str]] = {
    m.name: set(m.pretraining_overlap)
    for m in MODELS
    if m.pretraining_overlap is not None
}









MEEG_CLASSIC_DISPLAY: list[str] = [
    m.name for m in MODELS if m.family == "classic" and m.device == "eeg"
]
FMRI_CLASSIC_DISPLAY: list[str] = [
    m.name for m in MODELS if m.family == "classic" and m.device == "fmri"
]
EMG_CLASSIC_DISPLAY: list[str] = [
    m.name for m in MODELS if m.family == "classic" and m.device == "emg"
]
CLASSIC_DISPLAY: list[str] = (
    MEEG_CLASSIC_DISPLAY + FMRI_CLASSIC_DISPLAY + EMG_CLASSIC_DISPLAY
)
MEEG_FM_DISPLAY: list[str] = [
    m.name for m in MODELS if m.family == "foundation" and m.device == "eeg"
]
FMRI_FM_DISPLAY: list[str] = [
    m.name for m in MODELS if m.family == "foundation" and m.device == "fmri"
]
FM_DISPLAY: list[str] = MEEG_FM_DISPLAY + FMRI_FM_DISPLAY






DUMMY_DISPLAY = [
    "Chance",
    "Dummy",
    "Handcrafted",
]







FEATURE_BASED_COLOR = "#4ea64e"

MODEL_YEAR: dict[str, int] = {m.name: m.year for m in MODELS if m.year is not None}








_LORA_STRATEGY = "lora"
_LORA_PREFIX = f"{_LORA_STRATEGY}_r"


_STRATEGY_ORDER: dict[str, int] = {
    "linear_probe": 0,
    "attentive_probe": 1,
    _LORA_STRATEGY: 2,
    "finetune": 3,
}
_UNKNOWN_ORDER = 4
_PLAIN_STRATEGIES = tuple(s for s in _STRATEGY_ORDER if s != _LORA_STRATEGY)


class AdaptationMode(tp.NamedTuple):
    """An adaptation strategy, as tagged on a result row.

    Renders as ``{strategy}[_{aggregation}]``, with LoRA using ``lora_r{rank}``
    as its stem. The aggregation is part of the tag because presets differing
    only by it would otherwise merge everywhere downstream.
    """

    strategy: str
    aggregation: str = ""
    lora_rank: int | None = None

    @classmethod
    def parse(cls, tag: str) -> AdaptationMode:
        """Read a tag back. Unrecognised tags become a strategy of their own."""
        if tag.startswith(_LORA_PREFIX):
            rank, _, aggregation = tag[len(_LORA_PREFIX) :].partition("_")
            if rank.isdigit():
                return cls(_LORA_STRATEGY, aggregation, int(rank))
        for strategy in _PLAIN_STRATEGIES:
            if tag == strategy:
                return cls(strategy)
            if tag.startswith(f"{strategy}_"):
                return cls(strategy, tag[len(strategy) + 1 :])
        return cls(tag)

    @property
    def is_lora(self) -> bool:
        return self.lora_rank is not None

    @property
    def tag(self) -> str:
        stem = (
            self.strategy if self.lora_rank is None else f"{_LORA_PREFIX}{self.lora_rank}"
        )
        return f"{stem}_{self.aggregation}" if self.aggregation else stem

    @property
    def sort_key(self) -> tuple[int, int, str]:
        """Canonical order, by trainable-parameter budget: probes -> LoRA -> finetune."""
        order = _STRATEGY_ORDER.get(self.strategy, _UNKNOWN_ORDER)
        return (order, self.lora_rank or 0, self.aggregation)






TASK_CATEGORIES: dict[str, list[str]] = {
    "Cognitive": [
        "image",
        "sentence",
        "speech",
        "typing",
        "video",
        "word",
    ],
    "BCI": [
        "cvep",
        "mental_imagery",
        "motor_execution",
        "motor_imagery",
        "p3",
        "pose",
        "ssvep",
    ],
    "Evoked Responses": [
        "audiovisual_stimulus",
        "ern",
        "mismatch_negativity",
        "n170",
        "n2pc",
        "n400",
        "lrp",
    ],
    "Clinical": [
        "clinical_event",
        "dementia_diagnosis",
        "depression_diagnosis",
        "parkinsons_diagnosis",
        "pathology",
        "schizophrenia_diagnosis",
        "seizure",
    ],
    "Internal State": [
        "emotion",
        "mental_arithmetic",
        "mental_workload",
    ],
    "Sleep": [
        "sleep_arousal",
        "sleep_onset",
        "sleep_stage",
    ],
    "Phenotyping": [
        "age",
        "psychopathology",
        "sex",
    ],
    "Misc": [
        "artifact",
        "reaction_time",
    ],
}

TASK_TO_CATEGORY: dict[str, str] = {
    task: cat for cat, tasks in TASK_CATEGORIES.items() for task in tasks
}

CATEGORY_ROW_GROUPS: list[list[str]] = [
    ["Cognitive"],
    ["BCI"],
    ["Evoked Responses"],
    ["Clinical"],
    ["Internal State"],
    ["Phenotyping"],
    ["Sleep"],
    ["Misc"],
]

CATEGORY_ORDER: list[str] = [
    "Cognitive",
    "BCI",
    "Evoked Responses",
    "Clinical",
    "Internal State",
    "Sleep",
    "Phenotyping",
    "Misc",
]

CATEGORY_COLORS: dict[str, str] = {
    "Cognitive": "#0072B2",
    "BCI": "#E69F00",
    "Evoked Responses": "#009E73",
    "Clinical": "#D55E00",
    "Internal State": "#CC79A7",
    "Sleep": "#F0E442",
    "Phenotyping": "#56B4E9",
    "Misc": "#999999",
}





DEVICE_DISPLAY_NAMES: dict[str, str] = {
    "eeg": "EEG",
    "meg": "MEG",
    "fmri": "fMRI",
    "emg": "EMG",
    "fnirs": "fNIRS",
}

DEVICE_COLORS: dict[str, str] = {
    "eeg": "#0072B2",
    "meg": "#009E73",
    "fmri": "#D55E00",
    "emg": "#CC79A7",
    "fnirs": "#E69F00",
}












MODEL_PARAMS: dict[str, int] = load_param_counts()
