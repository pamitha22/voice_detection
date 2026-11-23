# Voice Check - detect REAL vs AI voice

## Files
- app.py            front end (Streamlit)
- detector.py       loads the trained model and predicts (used by app.py)
- train.py          trains the model
- cnn_model.py      the CNN
- dataset.py        finds files, splits train/val/test, builds PyTorch data
- features.py       audio -> log-mel spectrogram
- evaluate.py       accuracy, F1, ROC-AUC, EER
- make_demo_data.py synthetic clips ONLY to test that the code runs
- config.py         all settings

## Setup (Windows, VS Code terminal)
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt

## Real use
1. Put REAL voice clips in  data/real/
   Put AI-generated clips in data/fake/   (e.g. from Fake-or-Real, WaveFake, ASVspoof)
2. python train.py
3. streamlit run app.py

## Quick code test (not a real detector)
    python make_demo_data.py
    python train.py
    streamlit run app.py
Delete the demo_*.wav files and saved_model/voice_model.pt before training on real data.
