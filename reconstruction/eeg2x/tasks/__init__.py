"""Task interfaces: prediction-output schemas, validators, and HDF5 row
construction.

The three modules each define an ``EegSpec`` and a ``TASK_REGISTRY`` under the
same names, so import them explicitly::

    from eeg2x.tasks.image import Sample, TaskSpec, validate_output
    from eeg2x.tasks.text import TextSample

``image.py`` reads the EEG geometry (sampling rate, channel table, time window,
preprocessing steps) from the artifact HDF5 through
:meth:`eeg2x.tasks.image.EegSpec.from_h5`.
"""
__all__ = ["image", "speech", "text"]
