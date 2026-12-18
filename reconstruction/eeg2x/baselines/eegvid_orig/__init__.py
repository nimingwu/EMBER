"""EEGVid (Orig.) baseline package exposing the inference runner."""
from .runner import available_subjects, run_inference

__all__ = ["available_subjects", "run_inference"]
