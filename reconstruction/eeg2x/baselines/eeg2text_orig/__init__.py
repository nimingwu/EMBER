"""EEG-To-Text baseline: word-level EEG features decoded by BART."""
from .runner import run_inference
from .train import run_training

__all__ = ["run_inference", "run_training"]
