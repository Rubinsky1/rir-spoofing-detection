"""Add the demo room impulse to a local file or an in-memory upload."""

from io import BytesIO
from pathlib import Path

import soundfile as sf

from model.audio.preprocessing import AudioPreprocessor
from model.audio.rir import create_spoofed
from model.config import MAX_UPLOAD_BYTES, SAMPLE_RATE
from model.errors import InvalidAudioError
from model.voices.recordings import demo_response


def apply_rir(audio: Path | BytesIO) -> bytes:
    """Return a mono WAV with the measured response of room 1, mic 1."""

    response = demo_response()
    waveform = AudioPreprocessor.read_mono(audio).squeeze(0).numpy()
    if 44 + 2 * len(waveform) > MAX_UPLOAD_BYTES:
        raise InvalidAudioError("The output WAV exceeds 100 MiB")
    try:
        _, wet = create_spoofed(waveform, response, len(waveform), waveform)
    except ValueError as exc:
        raise InvalidAudioError("Cannot add reverb to silent audio") from exc

    output = BytesIO()
    sf.write(output, wet, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return output.getvalue()
