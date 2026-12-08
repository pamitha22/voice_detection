"""
detector.py - the REAL detector: a pre-trained wav2vec2 model from Hugging Face.

wav2vec2 has already "listened" to thousands of hours of speech. Researchers then
taught it to tell real voices from AI voices. We download that model and use it.

Switch model without editing code:   set VOICE_MODEL=abhishtagatya/wav2vec2-base-960h-itw-deepfake
(then run the app in the same terminal).
"""
import os

import numpy as np

MODEL_NAME = os.environ.get("VOICE_MODEL", "MelodyMachine/Deepfake-audio-detection")
FAKE_WORDS = ("fake", "spoof", "ai", "deepfake", "synthetic", "generated")   # label names that mean "AI"
WINDOW_SECONDS = 5          # long audio is judged in 5-second pieces
MAX_SECONDS = 20            # only the first 20 seconds are analysed (keeps it fast)

_cache = None               # the model is loaded once and reused


def windows(samples, sample_rate):
    """Cut audio into 5-second pieces; ignore a leftover tail shorter than 1 second."""
    size = WINDOW_SECONDS * sample_rate
    samples = samples[:MAX_SECONDS * sample_rate]
    pieces = [samples[start:start + size] for start in range(0, len(samples), size)]
    long_enough = [p for p in pieces if len(p) >= sample_rate]
    return long_enough or [samples]


def _load():
    """Download the model the first time (about 380 MB), then keep it in memory."""
    global _cache
    if _cache is None:
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
        extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
        model = AutoModelForAudioClassification.from_pretrained(MODEL_NAME).eval()
        labels = model.config.id2label                                   # e.g. {0: 'real', 1: 'fake'}
        fake_ids = [i for i, name in labels.items() if any(w in str(name).lower() for w in FAKE_WORDS)]
        if not fake_ids:
            raise RuntimeError(f"Cannot tell which label means AI. This model's labels are: {labels}")
        _cache = (extractor, model, fake_ids)
    return _cache


def predict(samples, sample_rate):
    """Return ("AI", confidence) or ("REAL", confidence). confidence is between 0 and 1."""
    import torch
    extractor, model, fake_ids = _load()

    target = extractor.sampling_rate                                     # the rate this model expects
    samples = np.asarray(samples, dtype=np.float32)
    if sample_rate != target:
        import librosa
        samples = librosa.resample(samples, orig_sr=sample_rate, target_sr=target)

    scores = []
    for piece in windows(samples, target):
        inputs = extractor(piece, sampling_rate=target, return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
        scores.append(float(probs[fake_ids].sum()))                      # probability the piece is AI

    p_ai = float(np.mean(scores))                                        # average over all pieces
    return ("AI", p_ai) if p_ai >= 0.5 else ("REAL", 1 - p_ai)
