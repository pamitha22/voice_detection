"""
train_probe.py - train a detector on YOUR real and fake clips.   Run:  python train_probe.py

Why this works better than a ready-made model: it learns from voices recorded the
way YOUR users will record them (same microphone, room, noise).

Needs: clips in data/real and data/fake (at least 10 each; 100+ each is much better).
"""
import json

import joblib
import librosa
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import MODEL_DIR, PROBE_PATH
from dataset import list_files, split_files
from embeddings import MAX_SECONDS, SR, embed, windows
from evaluate import compute_metrics


def featurize(items):
    """For every file: cut into 5 s pieces, make a fingerprint for each piece."""
    X, y, file_index = [], [], []
    for n, (path, label) in enumerate(items):
        try:
            samples, _ = librosa.load(path, sr=SR, mono=True, duration=MAX_SECONDS)
            for piece in windows(samples, SR):
                X.append(embed(piece))
                y.append(label)
                file_index.append(n)
        except Exception as err:
            print(f"  skipping {path.name}: {err}")
        if (n + 1) % 20 == 0:
            print(f"  {n + 1}/{len(items)} files done")
    return np.array(X), np.array(y), np.array(file_index)


def file_level(clf, X, y, file_index):
    """One score per FILE = average of its pieces (this is how the app judges a clip)."""
    probs = clf.predict_proba(X)[:, 1]
    files = np.unique(file_index)
    scores = np.array([probs[file_index == f].mean() for f in files])
    truth = np.array([y[file_index == f][0] for f in files])
    return truth, scores


def main():
    items = list_files()
    n_real = sum(1 for _, label in items if label == 0)
    n_fake = len(items) - n_real
    print(f"Found {n_real} REAL and {n_fake} AI clips")
    if min(n_real, n_fake) < 10:
        raise SystemExit("Need at least 10 clips in BOTH data/real and data/fake (100+ each is much better).")

    train_items, val_items, test_items = split_files(items)
    print(f"Split by file -> train {len(train_items)}, validation {len(val_items)}, test {len(test_items)}")

    print("Making wav2vec2 fingerprints (slow on a laptop CPU, be patient)...")
    Xtr, ytr, itr = featurize(train_items)
    Xva, yva, iva = featurize(val_items)
    Xte, yte, ite = featurize(test_items)

    best = None
    for C in (0.01, 0.1, 1.0, 10.0):                       # C = how strongly the model may fit the data
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))
        clf.fit(Xtr, ytr)
        truth, scores = file_level(clf, Xva, yva, iva)
        acc = compute_metrics(truth, scores)["accuracy"]
        print(f"  C={C:<5} validation accuracy {acc:.3f}")
        if best is None or acc > best[0]:
            best = (acc, C, clf)

    _, C, clf = best
    truth, scores = file_level(clf, Xte, yte, ite)
    metrics = compute_metrics(truth, scores)
    print(f"\nTEST RESULTS on hidden files (chosen C={C}):")
    for name, value in metrics.items():
        print(f"  {name:<9}: {value:.4f}")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(clf, PROBE_PATH)
    (MODEL_DIR / "probe_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved {PROBE_PATH}. Restart the app to use it.")


if __name__ == "__main__":
    main()
