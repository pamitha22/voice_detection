"""
app.py - the front end (Streamlit). Run with:  streamlit run app.py

What the user sees:
  1. Upload a voice clip
  2. Listen to it, see its waveform and spectrogram
  3. See the verdict: REAL or AI-GENERATED, with a confidence bar
"""
import os
import tempfile

import librosa
import librosa.display
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

matplotlib.use("Agg")                      # draw plots without opening a window

from detector import predict               # our (future) AI model

TARGET_SR = 16000                          # every clip is converted to 16,000 samples/second
MAX_SECONDS = 30                           # only analyse the first 30 s (keeps the app fast)

st.set_page_config(page_title="Voice Check", page_icon="🎙️", layout="centered")


# ---------------------------------------------------------------- helpers
def load_audio(uploaded_file):
    """Save the upload to a temp file, then load it as mono 16 kHz numbers."""
    suffix = os.path.splitext(uploaded_file.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        path = tmp.name
    try:
        samples, sr = librosa.load(path, sr=TARGET_SR, mono=True, duration=MAX_SECONDS)
    finally:
        os.remove(path)                    # always clean up the temp file
    return samples, sr


def plot_waveform(samples, sr):
    fig, ax = plt.subplots(figsize=(8, 2.2))
    librosa.display.waveshow(samples, sr=sr, ax=ax, color="#1f3a5f")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Loudness")
    fig.tight_layout()
    return fig


def plot_spectrogram(samples, sr):
    """Mel spectrogram = a 'picture of sound': time across, pitch up, brightness = energy."""
    mel = librosa.feature.melspectrogram(y=samples, sr=sr, n_mels=64)
    mel_db = librosa.power_to_db(mel, ref=np.max)          # convert to decibels (how humans hear)
    fig, ax = plt.subplots(figsize=(8, 3))
    img = librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel", ax=ax, cmap="magma")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.tight_layout()
    return fig


def show_verdict(label, confidence):
    if label == "AI":
        st.error(f"### AI-GENERATED voice\nConfidence: {confidence:.0%}")
    else:
        st.success(f"### REAL voice\nConfidence: {confidence:.0%}")
    st.progress(float(confidence))


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. Upload a voice clip\n"
        "2. The app cleans it and makes a spectrogram\n"
        "3. The model decides: **REAL** or **AI**\n"
    )
    demo = st.checkbox("Show sample result (demo values, not real)")

# ---------------------------------------------------------------- main page
st.title("Is this voice real or AI?")
st.caption("Upload a short voice clip (WAV, MP3, FLAC or OGG).")

uploaded = st.file_uploader("Voice clip", type=["wav", "mp3", "flac", "ogg"], label_visibility="collapsed")

if uploaded is None:
    st.info("Upload a clip to start.")
    st.stop()                              # stop here until a file is chosen

try:
    samples, sr = load_audio(uploaded)
except Exception:
    st.error("This file could not be read. Try a WAV or MP3 file.")
    st.stop()

if len(samples) < sr:                      # shorter than 1 second
    st.warning("The clip is very short. Use at least a few seconds for a reliable result.")

st.audio(uploaded)
st.write(f"Length analysed: **{len(samples) / sr:.1f} s**")

st.subheader("Waveform")
st.pyplot(plot_waveform(samples, sr))

st.subheader("Spectrogram")
st.pyplot(plot_spectrogram(samples, sr))

st.subheader("Result")
if demo:
    show_verdict("AI", 0.87)
    st.caption("Demo values only. This is not a real prediction.")
else:
    with st.spinner("Analysing..."):
        result = predict(samples, sr)
    if result is None:
        st.info("The detection model is not connected yet. "
                "The waveform and spectrogram above are real; the verdict will appear here once the model is trained.")
    else:
        show_verdict(*result)
