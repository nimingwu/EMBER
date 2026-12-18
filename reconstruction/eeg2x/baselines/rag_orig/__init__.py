"""RAG baseline: EEG encoding -> top-k retrieval -> LLM fusion."""
from .runner import run_inference
from .train import run_training

__all__ = ["run_inference", "run_training"]
