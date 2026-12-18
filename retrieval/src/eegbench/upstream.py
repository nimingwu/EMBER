"""Local upstream source verification and module loading."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from .config import UPSTREAM_COMMITS


def verify_local(root: Path, name: str) -> Path:
    """Return the local checkout directory for one upstream project."""
    repo = root / name
    if not repo.is_dir():
        raise FileNotFoundError(
            f"{name}: expected a local checkout under {repo} "
            f"(reference commit {UPSTREAM_COMMITS[name]})"
        )
    return repo


def verify_runtime(root: Path):
    repo = verify_local(root, "neuroai")
    import neuralbench
    import neuralset
    import neuraltrain

    for module in (neuralbench, neuraltrain, neuralset):
        if not Path(module.__file__).resolve().is_relative_to(repo.resolve()):
            raise RuntimeError(f"{module.__name__} must be installed from the local {repo}")
    return repo


def atm_module(root: Path):
    repo = verify_local(root, "ATM")
    spec = importlib.util.spec_from_file_location(
        "atm_preprocessing_utils", repo / "EEG-preprocessing" / "preprocessing_utils.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
