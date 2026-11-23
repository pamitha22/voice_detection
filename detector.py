"""
detector.py - used by the front end (app.py). Loads the trained model and
answers: is this voice REAL or AI?

Returns None if no model has been trained yet (run train.py first).
"""
import numpy as np

from config import MODEL_PATH, SAMPLE_RATE

_cache = None          # the model is loaded once, then reused (loading is slow)


def _load():
    global _cache
    if _cache is not None:
        return _cache
    if not MODEL_PATH.exists():
        return None
    import torch
    from cnn_model import VoiceCNN
    data = torch.load(MODEL_PATH, map_location="cpu")
    net = VoiceCNN()
    net.load_state_dict(data["state_dict"])
    net.eval()                                            # switch off training-only behaviour
    _cache = {"net": net, "mean": data["mean"], "std": data["std"]}
    return _cache


def predict(samples, sample_rate):
    """Return ("AI", confidence) or ("REAL", confidence); confidence is 0 to 1."""
    bundle = _load()
    if bundle is None:
        return None

    import torch
    from features import split_into_clips, to_log_mel

    samples = np.asarray(samples, dtype=np.float32)
    if sample_rate != SAMPLE_RATE:
        import librosa
        samples = librosa.resample(samples, orig_sr=sample_rate, target_sr=SAMPLE_RATE)

    clips = split_into_clips(samples)                                     # 4-second pieces
    batch = np.stack([(to_log_mel(c) - bundle["mean"]) / bundle["std"] for c in clips])
    x = torch.from_numpy(batch).unsqueeze(1)                              # (clips, 1, mels, time)
    with torch.no_grad():
        p_ai = float(torch.softmax(bundle["net"](x), dim=1)[:, 1].mean())  # average over all pieces

    return ("AI", p_ai) if p_ai >= 0.5 else ("REAL", 1 - p_ai)
