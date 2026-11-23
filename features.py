"""
features.py - turn audio into the 'picture' (log-mel spectrogram) the model reads.
"""
import librosa
import numpy as np

from config import CLIP_SECONDS, HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE

CLIP_SAMPLES = SAMPLE_RATE * CLIP_SECONDS


def fix_length(samples):
    """Cut or zero-pad to exactly 4 seconds. A neural network needs every input the same size."""
    if len(samples) >= CLIP_SAMPLES:
        return samples[:CLIP_SAMPLES]
    return np.pad(samples, (0, CLIP_SAMPLES - len(samples)))


def load_clip(path):
    """Read a file as mono 16 kHz audio, exactly 4 seconds long."""
    samples, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True, duration=CLIP_SECONDS)
    return fix_length(samples)


def to_log_mel(samples):
    """Audio numbers -> 2D array (N_MELS x time) in decibels."""
    mel = librosa.feature.melspectrogram(
        y=samples, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS)
    return librosa.power_to_db(mel, ref=1.0).astype(np.float32)


def split_into_clips(samples):
    """For long audio: cut into 4-second pieces (the last piece must be at least 2 s)."""
    if len(samples) <= CLIP_SAMPLES:
        return [fix_length(samples)]
    clips = []
    for start in range(0, len(samples), CLIP_SAMPLES):
        piece = samples[start:start + CLIP_SAMPLES]
        if len(piece) >= CLIP_SAMPLES // 2:
            clips.append(fix_length(piece))
    return clips or [fix_length(samples)]
