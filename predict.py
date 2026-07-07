# =====================================================
# Import Libraries
# =====================================================

import torch
import librosa
import numpy as np
import whisper

from model import LSTMModel

# =====================================================
# Device
# =====================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using Device :", device)

# =====================================================
# Load Whisper
# =====================================================

print("Loading Whisper Model...")

whisper_model = whisper.load_model("base")

print("Whisper Loaded Successfully!")

# =====================================================
# Emotion Labels
# =====================================================

emotion_labels = [
    "angry",
    "calm",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad",
    "surprised"
]

# =====================================================
# Sentiment Mapping
# =====================================================

sentiment_map = {
    "happy": "Positive",
    "calm": "Positive",
    "surprised": "Positive",
    "neutral": "Neutral",
    "sad": "Negative",
    "angry": "Negative",
    "fearful": "Negative",
    "disgust": "Negative"
}

# =====================================================
# Load Trained LSTM Model
# =====================================================

model = LSTMModel(
    input_size=40,
    hidden_size=256,
    num_classes=8
)

model.load_state_dict(
    torch.load(
        "saved_models/lstm_emotion_model.pth",
        map_location=device
    )
)

model.to(device)
model.eval()

print("\nModel Loaded Successfully!")

# =====================================================
# Speech To Text using Whisper
# =====================================================

def speech_to_text(audio_path):

    result = whisper_model.transcribe(audio_path)

    text = result["text"]

    return text.strip()

# =====================================================
# MFCC Feature Extraction
# =====================================================

def extract_feature(audio_path):

    signal, sr_rate = librosa.load(audio_path, sr=22050)

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sr_rate,
        n_mfcc=40
    )

    mfcc = np.mean(mfcc.T, axis=0)

    return mfcc

# =====================================================
# Prediction
# =====================================================

def predict(audio_path):

    # Speech To Text
    text = speech_to_text(audio_path)

    print("\nRecognized Text :")
    print(text)

    # Audio Feature Extraction
    feature = extract_feature(audio_path)

    feature = torch.tensor(
        feature,
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0)

    feature = feature.to(device)

    with torch.no_grad():

        output = model(feature)

        prediction = torch.argmax(output, dim=1).item()

    emotion = emotion_labels[prediction]

    sentiment = sentiment_map[emotion]

    print("\nPredicted Emotion :", emotion)

    print("Predicted Sentiment :", sentiment)

# =====================================================
# Audio File
# =====================================================

audio_file = "dataset/RAVDESS/Actor_01/03-01-03-01-01-01-01.wav"

predict(audio_file)