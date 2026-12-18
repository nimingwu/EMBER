"""Split stimulus groups once; never split repeated EEG rows independently."""

from __future__ import annotations

import unicodedata

from sklearn.model_selection import train_test_split

import hashlib
import json


def canonical_text(text: str) -> str:

    text = " ".join(unicodedata.normalize("NFC", text).split())
    if not text:
        raise ValueError("Empty stimulus text")
    return text


def text_id(text: str) -> str:

    return hashlib.sha256(json.dumps(canonical_text(text), ensure_ascii=False).encode()).hexdigest()


def split_groups(groups, test_fraction: float, validation_fraction: float, seed: int) -> dict:
    unique = sorted(set(groups))
    if not 0 <= test_fraction < 1 or not 0 < validation_fraction < 1 - test_fraction:
        raise ValueError("Invalid split fractions (validation fraction is of the whole pool)")
    train = unique
    test = []
    if test_fraction:
        train, test = train_test_split(unique, test_size=test_fraction, random_state=seed)
    train, val = train_test_split(
        train, test_size=validation_fraction / (1 - test_fraction), random_state=seed
    )
    return {
        g: phase
        for phase, subset in (("train", train), ("val", val), ("test", test))
        for g in subset
    }


def things_timeline_splits(subjects, sessions, validation_fraction=0.2, seed=33) -> dict:
    """Use NeuralBench's splitter in Gifford2022Large.iter_timelines order.

    A timeline is a whole subject/session/partition recording, not a time window.
    One representative row per recording suffices: PredefinedSplit uses unique().
    """
    import pandas as pd
    from neuralbench.transforms import PredefinedSplit

    if subjects != [f"sub-{i:02d}" for i in range(1, 11)] or sessions != 4:
        raise ValueError("Official ThingsEEG timeline split requires all 10 subjects / 4 sessions")
    rows = [
        {
            "timeline": f"Gifford2022Large:session={s},split={p},subject={i}",
            "split": p,
            "subject": f"sub-{i:02d}",
            "session": s,
            "partition": p,


            "type": "MneRaw",
            "start": 0.0,
            "duration": 1.0,
        }
        for i in range(1, 11)
        for s in range(1, 5)
        for p in ("train", "test")
    ]
    result = PredefinedSplit(
        test_split_query=None,
        col_name="split",
        valid_split_by="timeline",
        valid_split_ratio=validation_fraction,
        valid_random_state=seed,
    )._run(pd.DataFrame(rows))


    return {
        (r.subject, int(r.session), r.partition): (r.split, r.timeline) for r in result.itertuples()
    }


def validate_splits(rows: list[dict], policy: str = "stimulus_disjoint") -> dict:
    if policy not in ("stimulus_disjoint", "neuralbench_things_timeline"):
        raise ValueError(f"Unknown split policy: {policy}")
    ids = set()
    target_splits: dict[str, set] = {}
    counts = {"train": 0, "val": 0, "test": 0}
    for row in rows:
        if row["sample_id"] in ids:
            raise ValueError(f"Duplicate sample_id: {row['sample_id']}")
        ids.add(row["sample_id"])
        counts[row["split"]] += 1
        target_splits.setdefault(row["target_id"], set()).add(row["split"])
    if any(
        len(phases) != 1 and (policy == "stimulus_disjoint" or "test" in phases)
        for phases in target_splits.values()
    ):
        raise ValueError("Stimulus leakage across train/val/test")
    if policy == "neuralbench_things_timeline":
        timelines = {}
        for row in rows:
            timelines.setdefault(row["timeline"], set()).add(row["split"])
        if any(len(phases) != 1 for phases in timelines.values()):
            raise ValueError("Recording timeline crosses splits")
    if not all(counts.values()):
        raise ValueError(f"Empty split: {counts}")
    return {
        phase: {"samples": n, "targets": sum(phase in s for s in target_splits.values())}
        for phase, n in counts.items()
    }
