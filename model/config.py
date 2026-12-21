"""Settings shared by training and inference."""

SAMPLE_RATE = 16_000
EPOCHS = 15
TRAINING_SEED = 42
SPOOF_THRESHOLD = 0.5
EVALUATION_MODES = ("standard", "short", "leading_silence")
MAX_UPLOAD_BYTES = 100 * 1024**2
