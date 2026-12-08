"""
test_clips.py - measure how good the detector REALLY is on clips you trust.

1. Put real voices in   test_clips/real/
2. Put AI voices in     test_clips/fake/
3. Run:  python test_clips.py
It prints a table, your accuracy, and saves results.csv for your report.
"""
import csv

import librosa

from config import AUDIO_EXTENSIONS, BASE_DIR
from detector import predict

SR = 16000
FOLDERS = ((BASE_DIR / "test_clips" / "real", "REAL"), (BASE_DIR / "test_clips" / "fake", "AI"))


def main():
    rows = []
    for folder, truth in FOLDERS:
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() not in AUDIO_EXTENSIONS:
                continue
            samples, _ = librosa.load(path, sr=SR, mono=True, duration=20)
            label, confidence = predict(samples, SR)
            rows.append((path.name, truth, label, confidence, label == truth))
            print(f"{path.name:<35} truth={truth:<5} said={label:<5} ({confidence:.0%})  {'OK' if label == truth else 'WRONG'}")

    if not rows:
        raise SystemExit("No clips found. Put audio in test_clips/real and test_clips/fake.")

    correct = sum(1 for r in rows if r[4])
    print(f"\nAccuracy: {correct}/{len(rows)} = {correct / len(rows):.0%}")
    for truth in ("REAL", "AI"):
        group = [r for r in rows if r[1] == truth]
        if group:
            print(f"  {truth:<4} clips judged correctly: {sum(1 for r in group if r[4])}/{len(group)}")

    with open(BASE_DIR / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "truth", "app_said", "confidence", "correct"])
        for name, truth, label, conf, ok in rows:
            writer.writerow([name, truth, label, f"{conf:.3f}", ok])
    print("Saved results.csv")


if __name__ == "__main__":
    main()
