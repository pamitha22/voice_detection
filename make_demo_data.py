"""
make_demo_data.py - creates SYNTHETIC test clips so you can check that the whole
pipeline runs (train -> detect -> app) before you download a real dataset.

WARNING: these are artificial beeps, NOT real or AI voices. A model trained on
them proves the CODE works. It does NOT detect real AI voices. Never report its score.
"""
import numpy as np
import soundfile as sf

from config import CLIP_SECONDS, FAKE_DIR, REAL_DIR, SAMPLE_RATE, SEED

rng = np.random.default_rng(SEED)
N_PER_CLASS = 60


def make_clip(is_real):
    t = np.arange(SAMPLE_RATE * CLIP_SECONDS) / SAMPLE_RATE
    f0 = rng.uniform(100, 220)
    if is_real:                                   # wobbly pitch, pauses, breathy noise
        wobble = np.convolve(rng.normal(0, 1, len(t)), np.ones(2000) / 2000, mode="same") * 3
        pitch = f0 * (1 + 0.06 * np.sin(2 * np.pi * rng.uniform(0.5, 3) * t) + wobble)
        envelope = (0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(2, 4) * t)) ** 2
        noise = 0.05
    else:                                         # perfectly steady pitch, no pauses, almost no noise
        pitch = np.full_like(t, f0)
        envelope = np.ones_like(t)
        noise = 0.002
    phase = 2 * np.pi * np.cumsum(pitch) / SAMPLE_RATE
    signal = sum(np.sin(k * phase) / k for k in range(1, 6)) * envelope
    signal = signal + rng.normal(0, noise, len(t))
    return (0.8 * signal / (np.abs(signal).max() + 1e-9)).astype(np.float32)


def main():
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    FAKE_DIR.mkdir(parents=True, exist_ok=True)
    for i in range(N_PER_CLASS):
        sf.write(REAL_DIR / f"demo_real_{i:03d}.wav", make_clip(True), SAMPLE_RATE)
        sf.write(FAKE_DIR / f"demo_fake_{i:03d}.wav", make_clip(False), SAMPLE_RATE)
    print(f"Created {N_PER_CLASS} + {N_PER_CLASS} synthetic demo clips (NOT real voices).")


if __name__ == "__main__":
    main()
