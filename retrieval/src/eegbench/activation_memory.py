"""Opt-in activation recomputation without changing checkpoint parameter names."""

from functools import wraps

import torch
from torch.utils.checkpoint import checkpoint


def enable_activation_checkpointing(model, name):
    selected = []
    for path, module in model.named_modules():
        if name == "labram" and module.__class__.__name__ == "Labram":
            selected.extend((f"{path}.blocks.{i}", block) for i, block in enumerate(module.blocks))
        elif name == "reve" and module.__class__.__name__ == "REVE":
            for i, pair in enumerate(module.transformer.layers):
                selected.extend(
                    (f"{path}.transformer.layers.{i}.{j}", block) for j, block in enumerate(pair)
                )
    if not selected:
        raise ValueError(f"No supported activation checkpoint blocks found for {name}")
    for _, block in selected:
        if any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in block.modules()):
            raise ValueError("Refusing to recompute stateful batch normalization")
        original = block.forward

        def make_forward(original, block):
            @wraps(original)
            def forward(*args, **kwargs):
                if block.training and torch.is_grad_enabled():
                    return checkpoint(
                        original, *args, use_reentrant=False, preserve_rng_state=True, **kwargs
                    )
                return original(*args, **kwargs)

            return forward

        block.forward = make_forward(original, block)
    return [path for path, _ in selected]
