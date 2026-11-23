"""evaluate.py - measure how good the model is (accuracy, F1, ROC-AUC, EER)."""
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve


def compute_eer(y_true, y_prob):
    """Equal Error Rate: the point where false accepts equal false rejects. Lower is better."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


def predict_probs(model, loader, device):
    """Run the model over a loader. Returns (true labels, probability that each clip is AI)."""
    model.eval()
    labels, probs = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy().tolist())
            labels.extend(y.numpy().tolist())
    return np.array(labels), np.array(probs)


def compute_metrics(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if len(set(y_true.tolist())) == 2:                   # these need both classes present
        result["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        result["eer"] = compute_eer(y_true, y_prob)
    return result
