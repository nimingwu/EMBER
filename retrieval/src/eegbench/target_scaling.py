"""Training-sample target standardization shared by learned models and Dummy."""

import numpy as np


def fit_target_scaler(embeddings, indices, train_rows):
    import torch
    from neuraltrain.utils import StandardScaler

    if len(train_rows) < 2:
        raise ValueError("At least two training rows are required for target scaling")
    scaler = StandardScaler(dim=1)
    for chunk in np.array_split(np.arange(len(train_rows)), max(1, len(train_rows) // 512)):
        selected = [indices[str(train_rows[int(i)]["target_id"])] for i in chunk]
        scaler.partial_fit(torch.from_numpy(np.array(embeddings[selected], dtype=np.float32)))
    return scaler
