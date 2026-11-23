"""config.py - every setting of the backend in ONE place."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
REAL_DIR = BASE_DIR / "data" / "real"            # put REAL voice clips here
FAKE_DIR = BASE_DIR / "data" / "fake"            # put AI-GENERATED clips here
MODEL_DIR = BASE_DIR / "saved_model"
MODEL_PATH = MODEL_DIR / "voice_model.pt"        # written by train.py, read by detector.py

# ---- audio settings (every clip is converted to the same shape) ----
SAMPLE_RATE = 16000        # samples per second
CLIP_SECONDS = 4           # the model always sees exactly 4 seconds
N_FFT = 1024               # window size for the spectrogram
HOP_LENGTH = 512           # step between windows
N_MELS = 64                # number of frequency bands (height of the spectrogram picture)

# ---- training settings ----
EPOCHS = 15                # how many times the model sees the whole training set
BATCH_SIZE = 16            # clips processed together
LEARNING_RATE = 1e-3       # how big each learning step is
VAL_FRACTION = 0.15        # share of files used to pick the best epoch
TEST_FRACTION = 0.15       # share of files hidden until the very end
SEED = 42                  # fixed randomness = repeatable results

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg"}
LABELS = {0: "REAL", 1: "AI"}
