"""
diagnose.py - shows WHAT the model sees for one clip, so we can find why a
real voice is called AI.

Usage:  python diagnose.py clip.wav      (give the path to your audio file)
"""
import sys

import librosa
import numpy as np
import torch

import detector


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python diagnose.py <audio file>")

    extractor, model, fake_ids = detector._load()
    labels = model.config.id2label
    print("Model                 :", detector.MODEL_NAME)
    print("Model labels          :", labels)
    print("Labels counted as AI  :", [labels[i] for i in fake_ids])

    sr = extractor.sampling_rate
    samples, _ = librosa.load(sys.argv[1], sr=sr, mono=True, duration=detector.MAX_SECONDS)
    print(f"Clip                  : {len(samples) / sr:.1f} s, "
          f"peak {np.abs(samples).max():.3f}, average loudness {np.sqrt((samples ** 2).mean()):.4f}")

    print("\nScores for each 5-second piece:")
    for n, piece in enumerate(detector.windows(samples, sr), 1):
        inputs = extractor(piece, sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
        print(f"  piece {n}: " + "   ".join(f"{labels[i]} = {float(p):.2f}" for i, p in enumerate(probs)))


if __name__ == "__main__":
    main()
