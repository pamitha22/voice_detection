"""
train.py - train the model.   Run:  python train.py

Steps: find files -> split -> make spectrograms -> train -> keep the best epoch
       -> test once on the hidden test files -> save the model.
"""
import json
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from cnn_model import VoiceCNN
from config import (BATCH_SIZE, EPOCHS, LABELS, LEARNING_RATE, MODEL_DIR, MODEL_PATH, SEED)
from dataset import VoiceDataset, list_files, split_files
from evaluate import compute_metrics, predict_probs


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

    items = list_files()
    n_real = sum(1 for _, label in items if label == 0)
    n_fake = len(items) - n_real
    print(f"Found {n_real} REAL and {n_fake} AI clips")
    if min(n_real, n_fake) < 10:
        raise SystemExit("Need at least 10 clips in BOTH data/real and data/fake (more is much better).")

    train_items, val_items, test_items = split_files(items)
    print(f"Split -> train {len(train_items)}, validation {len(val_items)}, test {len(test_items)}")

    print("Building spectrograms (this can take a while)...")
    train_ds = VoiceDataset(train_items)
    mean, std = float(train_ds.x.mean()), float(train_ds.x.std()) + 1e-6   # computed on TRAIN only
    train_ds.normalise(mean, std)
    val_ds = VoiceDataset(val_items); val_ds.normalise(mean, std)
    test_ds = VoiceDataset(test_items); test_ds.normalise(mean, std)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VoiceCNN().to(device)

    counts = np.bincount(train_ds.y, minlength=2)                 # how many REAL vs AI in training
    weights = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)), dtype=torch.float32).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)                 # balances unequal class sizes
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    MODEL_DIR.mkdir(exist_ok=True)
    best_val_acc = -1.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()                                 # forget the last step's gradients
            loss = loss_fn(model(x), y)                           # how wrong is the model?
            loss.backward()                                       # work out how to improve
            optimizer.step()                                      # take the improvement step
            total_loss += loss.item() * len(y)

        y_true, y_prob = predict_probs(model, val_loader, device)
        val_acc = compute_metrics(y_true, y_prob)["accuracy"]
        print(f"Epoch {epoch:>2}/{EPOCHS}  train loss {total_loss / len(train_ds):.4f}  val accuracy {val_acc:.3f}")

        if val_acc > best_val_acc:                                # keep only the best version
            best_val_acc = val_acc
            torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std,
                        "classes": [LABELS[0], LABELS[1]]}, MODEL_PATH)

    # Final exam: the test files were never used for training or choosing the epoch.
    best = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(best["state_dict"])
    y_true, y_prob = predict_probs(model, test_loader, device)
    metrics = compute_metrics(y_true, y_prob)
    print("\nTEST RESULTS (hidden files):")
    for name, value in metrics.items():
        print(f"  {name:<9}: {value:.4f}")
    (MODEL_DIR / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nModel saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
