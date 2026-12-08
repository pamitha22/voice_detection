"""
app.py - the front end (Streamlit). Run with:  streamlit run app.py
"""
import os
import tempfile

import librosa
import librosa.display
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

matplotlib.use("Agg")

from detector import predict

TARGET_SR = 16000
MAX_SECONDS = 20
UNSURE_BELOW = 0.60                         # below this confidence we say "uncertain"

st.set_page_config(page_title="Voice Check", page_icon="🎙️", layout="centered")


def load_audio(uploaded_file):
    suffix = os.path.splitext(uploaded_file.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        path = tmp.name
    try:
        samples, sr = librosa.load(path, sr=TARGET_SR, mono=True, duration=MAX_SECONDS)
    finally:
        os.remove(path)
    return samples, sr


def plot_waveform(samples, sr):
    fig, ax = plt.subplots(figsize=(8, 2.2))
    librosa.display.waveshow(samples, sr=sr, ax=ax, color="#1f3a5f")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Loudness")
    fig.tight_layout()
    return fig


def plot_spectrogram(samples, sr):
    mel = librosa.feature.melspectrogram(y=samples, sr=sr, n_mels=64)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    fig, ax = plt.subplots(figsize=(8, 3))
    img = librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel", ax=ax, cmap="magma")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.tight_layout()
    return fig


def show_verdict(label, confidence):
    if confidence < UNSURE_BELOW:
        st.warning(f"### Uncertain\nThe model leans **{label}** but is only {confidence:.0%} sure. "
                   "Try a longer or cleaner clip.")
    elif label == "AI":
        st.error(f"### Likely AI-GENERATED\nConfidence: {confidence:.0%}")
    else:
        st.success(f"### Likely a REAL voice\nConfidence: {confidence:.0%}")
    st.progress(float(confidence))


with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. Upload a voice clip\n"
        "2. The audio is cleaned and cut into 5-second pieces\n"
        "3. A pre-trained wav2vec2 model scores each piece\n"
        "4. You see the average result\n"
    )
    st.header("Please note")
    st.markdown(
        "- Results are **estimates, not proof**. No detector is 100% accurate.\n"
        "- Use clips of **5 seconds or more** with one speaker.\n"
        "- Noise, phone-call quality and new AI tools can reduce accuracy.\n"
        "- Your audio is only analysed in memory and is not saved by this app."
    )
    demo = st.checkbox("Show sample result (demo values, not real)")

st.title("Is this voice real or AI?")
st.caption("Upload a short voice clip (WAV, MP3, FLAC or OGG).")

uploaded = st.file_uploader("Voice clip", type=["wav", "mp3", "flac", "ogg"], label_visibility="collapsed")

if uploaded is None:
    st.info("Upload a clip to start.")
    st.stop()

try:
    samples, sr = load_audio(uploaded)
except Exception:
    st.error("This file could not be read. Try a WAV or MP3 file.")
    st.stop()

if len(samples) < sr:
    st.error("The clip is shorter than 1 second. Upload a longer one.")
    st.stop()
if len(samples) < 3 * sr:
    st.warning("The clip is very short. Results are less reliable under about 5 seconds.")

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
    try:
        with st.spinner("Analysing... (the first run downloads the model, which can take a few minutes)"):
            label, confidence = predict(samples, sr)
        show_verdict(label, confidence)
    except Exception as err:
        st.error("The detection model could not run.")
        st.caption(f"Technical detail: {err.__class__.__name__}: {err}")
        st.info("Common causes: no internet on the first run (the model must download), "
                "the `transformers` library is not installed, or the computer ran out of memory.")
