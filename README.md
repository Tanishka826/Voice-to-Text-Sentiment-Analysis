Voice-to-Text Sentiment Analysis

This project performs Speech Emotion Recognition (SER) by converting speech into text using OpenAI Whisper and classifying emotions using an LSTM-based Deep Learning model trained on the RAVDESS dataset.

Features
Speech-to-Text using OpenAI Whisper
Emotion Classification using LSTM
Trained on the RAVDESS Dataset
Predict emotion from custom audio files
Deep Learning based Speech Emotion Recognition
Technologies Used
Python
PyTorch
OpenAI Whisper
Librosa
NumPy
Pandas
Scikit-learn
Matplotlib
Project Structure
Voice-to-Text-Sentiment-Analysis/
│
├── dataset/
│   └── RAVDESS/
│
├── saved_models/
│
├── dataset.py
├── train.py
├── predict.py
├── model.py
├── requirements.txt
├── README.md
└── .gitignore
Dataset

The project uses the RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song) dataset.

Emotions included:
Neutral
Calm
Happy
Sad
Angry
Fearful
Disgust
Surprised

Installation
Clone the repository
git clone https://github.com/Tanishka826/Voice-to-Text-Sentiment-Analysis.git
Go to the project directory
cd Voice-to-Text-Sentiment-Analysis

Install dependencies
pip install -r requirements.txt
Training

Run
python train.py
Prediction

Run

python predict.py
Model Performance
Training Accuracy: 85.53%
Test Accuracy: 75.00%
Future Improvements
Real-time emotion detection
Web interface using Flask/Streamlit
Better feature extraction
Transformer-based emotion classification
Larger multilingual datasets

 Author:-
Tanishka Agrawal
B.Tech CSE (AI & ML)
GLA University
GitHub: https://github.com/Tanishka826
