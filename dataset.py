"""
dataset.py - find the audio files, split them, and feed them to PyTorch.

We split by FILE (not by clip) so the same recording never appears in both
training and testing. Otherwise the score would be fake-high (data leakage).
"""
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from config import (AUDIO_EXTENSIONS, FAKE_DIR, REAL_DIR, SEED, TEST_FRACTION, VAL_FRACTION)
from features import load_clip, to_log_mel


def list_files():
    """Return [(path, label), ...]  label 0 = REAL, 1 = AI."""
    items = []
    for folder, label in ((REAL_DIR, 0), (FAKE_DIR, 1)):
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() in AUDIO_EXTENSIONS:
                items.append((path, label))
    return items


def split_files(items):
    """Shuffle each class separately, then cut into train / validation / test."""
    rng = random.Random(SEED)
    by_label = {0: [], 1: []}
    for item in items:
        by_label[item[1]].append(item)

    train, val, test = [], [], []
    for group in by_label.values():
        rng.shuffle(group)
        n = len(group)
        n_test = max(1, int(n * TEST_FRACTION))
        n_val = max(1, int(n * VAL_FRACTION))
        test += group[:n_test]
        val += group[n_test:n_test + n_val]
        train += group[n_test + n_val:]
    return train, val, test


class VoiceDataset(Dataset):
    def __init__(self, items):
        features, labels = [], []
        for path, label in items:
            try:
                features.append(to_log_mel(load_clip(path)))
                labels.append(label)
            except Exception as err:                     # a broken file should not stop training
                print(f"  skipping {path.name}: {err}")
        if not features:
            raise SystemExit("No readable audio files found.")
        self.x = np.stack(features)                      # shape (N, N_MELS, time)
        self.y = np.array(labels, dtype=np.int64)

    def normalise(self, mean, std):
        """Scale values so they are small and centred. Networks learn faster this way."""
        self.x = (self.x - mean) / std

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        picture = torch.from_numpy(self.x[index]).unsqueeze(0)   # add a 'channel' dimension
        return picture, int(self.y[index])
