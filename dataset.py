# ==========================================
# Import Libraries
# ==========================================

import os
import librosa
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Dataset Path
DATASET_PATH = "dataset/RAVDESS"

# Emotion Mapping
emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

data = []

# ==========================================
# Read Dataset
# ==========================================

for actor in os.listdir(DATASET_PATH):

    actor_path = os.path.join(DATASET_PATH, actor)

    if not os.path.isdir(actor_path):
        continue

    for file in os.listdir(actor_path):

        if file.endswith(".wav"):

            emotion_code = file.split("-")[2]

            emotion = emotion_map[emotion_code]

            path = os.path.join(actor_path, file)

            data.append([path, emotion])

df = pd.DataFrame(data, columns=["path", "emotion"])

print(df.head())

print("\nTotal Samples :", len(df))

# ==========================================
# Data Augmentation
# ==========================================

def add_noise(signal):

    noise = np.random.randn(len(signal))

    return signal + 0.005 * noise


def pitch_shift(signal, sr):

    return librosa.effects.pitch_shift(
        signal,
        sr=sr,
        n_steps=2
    )


def time_stretch(signal):

    return librosa.effects.time_stretch(
        signal,
        rate=0.9
    )

# ==========================================
# Feature Extraction (MFCC + Chroma + Mel)
# ==========================================

features = []
labels = []

for index, row in df.iterrows():

    signal, sr = librosa.load(row["path"], sr=22050)

    # Original
    signals = [
        signal,
        add_noise(signal),
        pitch_shift(signal, sr),
        time_stretch(signal)
    ]

    for sig in signals:

        # MFCC
        mfcc = librosa.feature.mfcc(
            y=sig,
            sr=sr,
            n_mfcc=40
        )
        mfcc = np.mean(mfcc.T, axis=0)

        # Chroma
        chroma = librosa.feature.chroma_stft(
            y=sig,
            sr=sr
        )
        chroma = np.mean(chroma.T, axis=0)

        # Mel Spectrogram
        mel = librosa.feature.melspectrogram(
            y=sig,
            sr=sr
        )
        mel = np.mean(mel.T, axis=0)

        # Final Feature Vector
        feature = np.hstack((mfcc, chroma, mel))

        features.append(feature)
        labels.append(row["emotion"])

X = np.array(features)
y = np.array(labels)

# ==========================================
# Feature Scaling
# ==========================================

scaler = StandardScaler()

X = scaler.fit_transform(X)

print("\nFeature Shape :", X.shape)

print("Total Features :", X.shape[1])

print("\nTotal Augmented Samples :", len(X))

print("\nEmotion Classes :")

print(np.unique(y))