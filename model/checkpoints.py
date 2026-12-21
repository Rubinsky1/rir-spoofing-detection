"""
The bundled CNN contains plain weights. New runs also record their settings.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from model import storage
from model.architectures import build_detector
from model.audio.preprocessing import feature_settings
from model.config import SPOOF_THRESHOLD
from model.errors import CheckpointError

FORMAT_VERSION = 1


@dataclass(frozen=True)
class TrainingInfo:
    """Record which validation result selected these weights."""

    best_epoch: int
    validation_balanced_accuracy: float
    seed: int
    initialized_from_checkpoint: bool
    dataset: str | None = None

    def __post_init__(self) -> None:
        if type(self.best_epoch) is not int or self.best_epoch < 1:
            raise ValueError("Invalid training epoch")
        accuracy = self.validation_balanced_accuracy
        if type(accuracy) not in (int, float) or not 0 <= accuracy <= 1:
            raise ValueError("Invalid validation accuracy")
        if (
            type(self.seed) is not int
            or type(self.initialized_from_checkpoint) is not bool
        ):
            raise ValueError("Invalid training settings")
        if self.dataset is not None and not isinstance(self.dataset, str):
            raise ValueError("Invalid dataset name")


@dataclass(frozen=True)
class Checkpoint:
    """Weights and the settings needed to interpret them."""

    architecture: str
    state_dict: dict[str, torch.Tensor]
    training: TrainingInfo | None = None

    def describe(self) -> dict[str, object]:
        """Print the metadata without serializing the tensors."""

        return {
            "format_version": FORMAT_VERSION if self.training else None,
            "architecture": self.architecture,
            "features": feature_settings(),
            "threshold": SPOOF_THRESHOLD,
            "training": asdict(self.training) if self.training else None,
            "settings_source": "checkpoint"
            if self.training
            else "assumed for plain weights",
        }

    def build(self) -> nn.Module:
        """Check the actual layer names and shapes, including for inspection."""

        try:
            model = build_detector(self.architecture)
            model.load_state_dict(self.state_dict, strict=True)
            return model
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            raise CheckpointError(
                f"Invalid {self.architecture} weights: {exc}"
            ) from exc

    def save(self, path: Path) -> None:
        """Write a new experiment once, after selecting its best epoch."""

        with storage.staging(path) as file:
            torch.save({**self.describe(), "state_dict": self.state_dict}, file)


def unpack(data: dict[str, Any]) -> Checkpoint:
    """Refuse weights trained with another input representation or threshold."""

    if "state_dict" not in data:
        return Checkpoint("cnn", data)
    version = data.get("format_version")
    if type(version) is not int or version != FORMAT_VERSION:
        raise ValueError(f"Unsupported checkpoint format: {version}")
    if (
        data["features"] != feature_settings()
        or data["threshold"] != SPOOF_THRESHOLD
    ):
        raise ValueError("Incompatible audio settings or decision threshold")
    return Checkpoint(
        data["architecture"],
        data["state_dict"],
        TrainingInfo(**data["training"]),
    )


def read_checkpoint(name: str = "demo") -> Checkpoint:
    """Always deserialize on CPU so a laptop can open GPU training runs."""

    path = storage.checkpoint(name)
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(data, dict):
            raise ValueError("Expected a checkpoint dictionary")
        checkpoint = unpack(data)
        state = checkpoint.state_dict
        if (
            not isinstance(state, dict)
            or not state
            or not all(
                isinstance(k, str) and isinstance(v, torch.Tensor)
                for k, v in state.items()
            )
        ):
            raise ValueError("Expected named weight tensors")
        return checkpoint
    except Exception as exc:
        raise CheckpointError(f"Cannot load {path}: {exc}") from exc
