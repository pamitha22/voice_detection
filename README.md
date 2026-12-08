# Voice Check - REAL vs AI voice detector

Front end (app.py) + pre-trained wav2vec2 detector (detector.py).

## Setup (Windows)
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt

## Run
    streamlit run app.py
The first analysis downloads the model (~380 MB). Needs internet once.

## Measure real accuracy
Put real voices in test_clips/real and AI voices in test_clips/fake, then:
    python test_clips.py

## Use a different model
    set VOICE_MODEL=abhishtagatya/wav2vec2-base-960h-itw-deepfake
    streamlit run app.py

## Train your own small CNN (optional, separate path)
train.py, cnn_model.py, dataset.py, features.py, evaluate.py, make_demo_data.py
