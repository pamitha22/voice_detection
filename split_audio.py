"""Cut long recordings into 4-second clips.
Usage: python split_audio.py <input_folder> <output_folder>"""
import sys
from pathlib import Path

import librosa
import soundfile as sf

from config import AUDIO_EXTENSIONS, CLIP_SECONDS, SAMPLE_RATE


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python split_audio.py <input_folder> <output_folder>")
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)

    size = SAMPLE_RATE * CLIP_SECONDS
    count = 0
    for path in sorted(src.rglob("*")):
        if path.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        samples, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        for i, start in enumerate(range(0, len(samples) - size + 1, size)):
            sf.write(dst / f"{path.stem}_{i:03d}.wav", samples[start:start + size], SAMPLE_RATE)
            count += 1
    print(f"Created {count} clips in {dst}")


if __name__ == "__main__":
    main()
