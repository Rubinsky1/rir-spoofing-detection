"""Read the plain PyTorch state dictionaries used by the project."""

from pathlib import Path

import torch
from torch import nn

from model.errors import CheckpointError


def load_weights(model: nn.Module, path: Path) -> None:
    """Load weights onto the device already chosen for this model."""

    device = next(model.parameters()).device
    try:
        # A checkpoint trained on a GPU must also open on a CPU-only laptop.
        state = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(state)
    except Exception as exc:
        # PyTorch can report file, decoding or layer shape errors here.
        raise CheckpointError(f"Cannot load checkpoint {path}: {exc}") from exc
