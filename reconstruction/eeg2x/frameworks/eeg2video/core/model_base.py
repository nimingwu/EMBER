"""BaseModel — abstract interface for all EEG models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, List


class BaseModel(ABC):
    """Base class for all models; subclasses implement generate().

    Lifecycle:
        model = MyModel()
        model.load()
        outputs = model.generate(inputs)   # inputs = list of EEGSample-like dicts
        model.unload()

    Optional:
        model.train(config)  # if the model supports training
    """

    @abstractmethod
    def load(self):
        """Load model weights, initialise resources. Called once before generate()."""
        ...

    @abstractmethod
    def generate(self, inputs: List[Any]) -> List[Any]:
        """Run inference on a batch of samples.

        Parameters
        ----------
        inputs : list of dict
            Each dict carries the fields produced by Sample.from_h5_row() or the
            h5-based ground-truth extraction:
              - sample_id : str
              - eeg_data  : ndarray (n_channels, n_times) or data_ref string
              - ground_truth : varies by task

        Returns
        -------
        outputs : list of dict
            Each dict follows the task's prediction format, e.g.:
              image_retrieval:  {"ranked_indices": [index, ...]}
              word_decoding:    {"predicted_word": "<word>"}
              sentence_gen:     {"generated_text": "<text>"}
              image_generation: {"path": "<generated image path>"}
        """
        ...

    def train(self, config=None):
        """Train the model. Raises NotImplementedError by default.

        Subclasses that support training override this; the config dict
        carries data paths, hyperparameters, etc.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement train(). "
            "Use a separate training script or override train()."
        )

    def unload(self):
        """Release GPU memory, close files. Called once after generate()."""
        pass
