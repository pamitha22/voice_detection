"""
embeddings.py - turn a voice clip into a "fingerprint" (a list of numbers).

We use wav2vec2 (already trained on thousands of hours of speech) but we do NOT
change it ("frozen"). We only read its internal numbers. A small classifier is
then trained on those fingerprints from YOUR real and fake clips.
"""
import numpy as np

BASE_MODEL = "facebook/wav2vec2-base"
LAYERS = (4, 8, 12)          # which internal layers to read (middle layers hold voice-quality detail)
SR = 16000
WINDOW_SECONDS = 5           # long audio is cut into 5-second pieces
MAX_SECONDS = 20             # only the first 20 seconds are used

_cache = None


def windows(samples, sample_rate):
    """Cut audio into 5-second pieces; ignore a leftover tail shorter than 1 second."""
    size = WINDOW_SECONDS * sample_rate
    samples = samples[:MAX_SECONDS * sample_rate]
    pieces = [samples[start:start + size] for start in range(0, len(samples), size)]
    long_enough = [p for p in pieces if len(p) >= sample_rate]
    return long_enough or [samples]


def _load():
    global _cache
    if _cache is None:
        from transformers import AutoFeatureExtractor, AutoModel
        extractor = AutoFeatureExtractor.from_pretrained(BASE_MODEL)
        model = AutoModel.from_pretrained(BASE_MODEL).eval()
        _cache = (extractor, model)
    return _cache


def embed(samples):
    """1D audio at 16 kHz -> 1D fingerprint (3 layers x 768 numbers)."""
    import torch
    extractor, model = _load()
    inputs = extractor(np.asarray(samples, dtype=np.float32), sampling_rate=SR, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    # hidden_states[0] is the input layer, [1]..[12] are the 12 transformer layers.
    # Average each layer over time so every clip gives the same-size fingerprint.
    parts = [out.hidden_states[layer][0].mean(dim=0) for layer in LAYERS]
    return torch.cat(parts).numpy()
