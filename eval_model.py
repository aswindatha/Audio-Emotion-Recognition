import os
import numpy as np
import librosa
import random
from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score

# Load the trained model
model_path = r'audio_emotion_recognition_model.h5'
model = load_model(model_path)

# Emotion labels
labels = ['Angry', 'Happy', 'Sad', 'Neutral', 'Fearful', 'Disgusted', 'Surprised']

# Path to the dataset folder (update if needed)
data_folder = "data"  # This folder should contain subfolders named after emotions

# Function to preprocess and predict emotion for a single .wav file
def predict_emotion(file_path):
    sample_rate = 22050
    max_pad_len = 500
    try:
        # Load audio file
        audio, sr = librosa.load(file_path, sr=sample_rate)
        # Extract MFCC features
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        # Pad or truncate to the required length
        if mfcc.shape[1] < max_pad_len:
            pad_width = max_pad_len - mfcc.shape[1]
            mfcc = np.pad(mfcc, pad_width=((0, 0), (0, pad_width)), mode='constant')
        else:
            mfcc = mfcc[:, :max_pad_len]
        # Add channel and batch dimensions
        features = mfcc[np.newaxis, ..., np.newaxis]
        # Predict emotion
        prediction = model.predict(features)
        # Get the label with the highest probability
        predicted_label = labels[np.argmax(prediction)]
        return predicted_label
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

# Collect audio files from all emotion folders
all_files = []
for emotion in os.listdir(data_folder):
    emotion_path = os.path.join(data_folder, emotion)
    if os.path.isdir(emotion_path):
        files = [os.path.join(emotion_path, f) for f in os.listdir(emotion_path) if f.endswith('.wav')]
        all_files.extend([(f, emotion) for f in files])

# Select random samples
num_samples = min(500, len(all_files))  # Use up to 100 random samples
random.shuffle(all_files)
test_files = all_files[:num_samples]

# Evaluate accuracy
y_true, y_pred = [], []
for file_path, true_label in test_files:
    predicted_label = predict_emotion(file_path)
    if predicted_label:
        y_true.append(true_label)
        y_pred.append(predicted_label)

# Calculate accuracy
accuracy = accuracy_score(y_true, y_pred) * 100 if y_true else 0
print(f"Model Accuracy on {num_samples} random samples: {accuracy:.2f}%")
