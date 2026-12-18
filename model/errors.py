"""Errors that the application can report separately from a failed process."""


class InvalidAudioError(ValueError):
    """The detector cannot extract useful features from this recording."""


class CheckpointError(RuntimeError):
    """The requested detector weights could not be loaded."""
