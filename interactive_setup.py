"""
Interactive Setup - Run this to get into interactive mode with model loaded
Usage: python -i interactive_setup.py
"""

import librosa
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv1D, Activation, Dropout, MaxPooling1D, Flatten, Dense

print("="*70)
print("Loading Emotion Detection Model...")
print("="*70)

# Build model architecture
model = Sequential()
model.add(Conv1D(filters=128, kernel_size=5, padding='same', input_shape=(216, 1)))
model.add(Activation('relu'))
model.add(Conv1D(filters=128, kernel_size=5, padding='same'))
model.add(Activation('relu'))
model.add(Dropout(0.1))
model.add(MaxPooling1D(pool_size=8, strides=8))
model.add(Conv1D(filters=128, kernel_size=5, padding='same'))
model.add(Activation('relu'))
model.add(Conv1D(filters=128, kernel_size=5, padding='same'))
model.add(Activation('relu'))
model.add(Conv1D(filters=128, kernel_size=5, padding='same'))
model.add(Activation('relu'))
model.add(Dropout(0.2))
model.add(Conv1D(filters=128, kernel_size=5, padding='same'))
model.add(Activation('relu'))
model.add(Flatten())
model.add(Dense(units=10))
model.add(Activation('softmax'))

# Load weights
model.load_weights("saved_models/Emotion_Voice_Detection_Model.h5")
model.compile(loss='categorical_crossentropy', optimizer='rmsprop', metrics=['accuracy'])

# Emotion labels
emotions = ['female_angry', 'female_calm', 'female_fearful', 'female_happy', 'female_sad',
            'male_angry', 'male_calm', 'male_fearful', 'male_happy', 'male_sad']

print("Model loaded successfully!")
print("="*70)

# Helper function for easy testing
def test_audio(file_path):
    """
    Test emotion detection on an audio file.
    
    Usage:
        test_audio(r'C:\\Users\\shrin\\Music\\song.mp3')
    """
    print(f"\nProcessing: {file_path.split(chr(92))[-1]}")
    
    # Extract features
    data, sr = librosa.load(file_path, res_type='kaiser_fast', duration=2.5, sr=22050*2, offset=0.5)
    mfccs = np.mean(librosa.feature.mfcc(y=data, sr=sr, n_mfcc=13), axis=0)
    
    livedf2 = pd.DataFrame(data=mfccs)
    livedf2 = livedf2.stack().to_frame().T
    twodim = np.expand_dims(livedf2, axis=2)
    
    # Predict
    preds = model.predict(twodim, verbose=0)
    
    # Results
    idx = np.argmax(preds[0])
    confidence = preds[0][idx]
    
    print("\n" + "="*70)
    print(f"PREDICTED EMOTION: {emotions[idx].upper()}")
    print(f"CONFIDENCE: {confidence*100:.2f}%")
    print("="*70)
    
    print("\nAll Predictions:")
    sorted_preds = sorted(
        [(emotions[i], float(preds[0][i])) for i in range(10)],
        key=lambda x: x[1],
        reverse=True
    )
    
    for i, (emo, prob) in enumerate(sorted_preds, 1):
        bar_length = int(prob * 50)
        bar = "#" * bar_length
        marker = ">>>" if i == 1 else "   "
        print(f"{marker} {emo:20s} {prob*100:6.2f}% [{bar}]")
    
    print("="*70 + "\n")
    
    return emotions[idx], confidence

print("\n" + "="*70)
print("READY FOR INTERACTIVE MODE!")
print("="*70)
print("\nAvailable functions:")
print("  test_audio(file_path) - Test emotion detection on an audio file")
print("\nExample:")
print('  test_audio(r"C:\\Users\\shrin\\Music\\song.mp3")')
print("\nVariables available:")
print("  model - The loaded emotion detection model")
print("  emotions - List of emotion labels")
print("\nType 'exit()' to quit")
print("="*70 + "\n")

