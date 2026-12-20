"""Read the original state dictionaries and save self-describing checkpoints."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from model.architectures import (
    ARCHITECTURES,
    DEFAULT_ARCHITECTURE,
    build_detector,
)
from model.audio.preprocessing import feature_settings
from model.config import DEFAULT_CHECKPOINT, SPOOF_THRESHOLD, environment_path
from model.errors import CheckpointError

FORMAT_VERSION = 1


@dataclass(frozen=True)
class TrainingInfo:
    """Describe the validation result that selected these weights."""

    best_epoch: int
    validation_balanced_accuracy: float
    seed: int
    initialized_from_checkpoint: bool

    def __post_init__(self) -> None:
        """Reject malformed training records before reporting their results."""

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


@dataclass(frozen=True)
class Checkpoint:
    """Keep weights separate from the small amount of data we print as JSON."""

    architecture: str
    state_dict: dict[str, torch.Tensor]
    training: TrainingInfo | None = None

    def metadata(self) -> dict[str, object]:
        """Distinguish recorded settings from assumptions about old weights."""

        return {
            "format_version": FORMAT_VERSION if self.training else None,
            "architecture": self.architecture,
            "features": feature_settings(),
            "threshold": SPOOF_THRESHOLD,
            "training": asdict(self.training) if self.training else None,
        }

    def describe(self) -> dict[str, object]:
        """Tell readers which settings were actually recorded by training."""

        return {
            **self.metadata(),
            "settings_source": "checkpoint"
            if self.training
            else "assumed for plain wieghts",
        }

    def apply(self, model: nn.Module) -> None:
        """Check every layer name and shape when copying the weights."""

        try:
            model.load_state_dict(self.state_dict, strict=True)
        except (ValueError, TypeError, RuntimeError) as exc:
            raise CheckpointError(
                f"Weights do not fit the selected {self.architecture} model: "
                f"{exc}"
            ) from exc

    def build(self) -> nn.Module:
        """Create the network described by this file on the CPU."""

        model = build_detector(self.architecture)
        self.apply(model)
        return model


def save_checkpoint(
    path: Path, model: nn.Module, architecture: str, training: TrainingInfo
) -> None:
    """
    Save tensors and simple values that PyTorch can load with weights_only.
    """

    checkpoint = Checkpoint(architecture, model.state_dict(), training)
    torch.save(
        {**checkpoint.metadata(), "state_dict": checkpoint.state_dict}, path
    )


def _unpack(data: dict[str, Any], requested: str | None) -> Checkpoint:
    """Use the current settings only when they agree with the saved ones."""

    if "state_dict" not in data:
        # The original CNN file contains only named tensors and no training log.
        return Checkpoint(requested or DEFAULT_ARCHITECTURE, data)

    version = data.get("format_version")
    if type(version) is not int or version != FORMAT_VERSION:
        raise ValueError(f"Unsupported checkpoint format version: {version}")

    name = data["architecture"]
    if requested is not None and requested != name:
        raise ValueError(
            f"Requested {requested}, but the checkpoint specifies {name}"
        )
    if data["features"] != feature_settings():
        raise ValueError("Checkpoint preprocessing differs from this model")
    if data["threshold"] != SPOOF_THRESHOLD:
        raise ValueError("Checkpoint threshold differs from this model")

    training = TrainingInfo(**data["training"])
    return Checkpoint(name, data["state_dict"], training)


def read_checkpoint(
    path: Path | None = None, architecture: str | None = None
) -> Checkpoint:
    """Open CPU or GPU weights on the CPU, even on a laptop without CUDA."""

    if path is None:
        path = environment_path("RIR_CHECKPOINT", DEFAULT_CHECKPOINT)

    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(data, dict):
            raise ValueError("Expected a checkpoint dictionary")
        checkpoint = _unpack(data, architecture)
        if checkpoint.architecture not in ARCHITECTURES:
            raise ValueError(f"Unknown architecture: {checkpoint.architecture}")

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
        # The backend maps checkpoint failures to HTTP 503.
        raise CheckpointError(f"Cannot load checkpoint {path}: {exc}") from exc


def load_weights(model: nn.Module, path: Path) -> None:
    """Keep the original helper for callers that already built a network."""

    read_checkpoint(path).apply(model)
