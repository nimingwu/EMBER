"""Process-level seeding of ``random``, ``numpy``, ``torch`` and ``PYTHONHASHSEED``."""
from __future__ import annotations

import os
import random

from eeg2x.protocol import SEED


def seed_everything(seed: int = SEED) -> int:
    """Seed every random source and return the seed used.

    Sets deterministic cuDNN options and fixes ``PYTHONHASHSEED``. Use
    :func:`eeg2x.protocol.derive_seed` for a second independent stream.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    import numpy as np



    np.random.seed(int(seed) % (2 ** 32))
    try:
        import torch
    except ImportError:
        return seed
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return seed


def seed_worker(worker_id: int) -> None:
    """Deterministic DataLoader worker initializer."""
    worker_seed = (SEED + int(worker_id)) % (2 ** 32)
    random.seed(worker_seed)
    import numpy as np

    np.random.seed(worker_seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(worker_seed)


__all__ = ["seed_everything", "seed_worker"]
