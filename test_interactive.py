"""
Interactive test - Manually rebuild model to avoid Keras version issues
Run: python -i test_interactive.py
Then you'll be in interactive mode with the model loaded
"""

import librosa
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv1D, Activation, Dropout, MaxPooling1D, Flatten, Dense

print("="*70)
print("Building model architecture manually...")
print("="*70)

# Manually build the model architecture from model.json
model = Sequential()

# First Conv1D layer with input shape
model.add(Conv1D(filters=128, kernel_size=5, padding='same', input_shape=(216, 1)))
model.add(Activation('relu'))

# Second Conv1D
model.add(Conv1D(filters=128, kernel_size=5, padding='same'))
model.add(Activation('relu'))
model.add(Dropout(0.1))
model.add(MaxPooling1D(pool_size=8, strides=8))

# Third Conv1D
model.add(Conv1D(filters=128, kernel_size=5, padding='same'))
model.add(Activation('relu'))

# Fourth Conv1D
model.add(Conv1D(filters=128, kernel_size=5, padding='same'))
model.add(Activation('relu'))

# Fifth Conv1D
model.add(Conv1D(filters=128, kernel_size=5, padding='same'))
model.add(Activation('relu'))
model.add(Dropout(0.2))

# Sixth Conv1D
model.add(Conv1D(filters=128, kernel_size=5, padding='same'))
model.add(Activation('relu'))

# Flatten and Dense
model.add(Flatten())
model.add(Dense(units=10))
model.add(Activation('softmax'))

print("Model architecture built!")
print("Loading weights...")

# Load weights
model.load_weights("saved_models/Emotion_Voice_Detection_Model.h5")
print("Weights loaded!")

# Compile
try:
    opt = keras.optimizers.RMSprop(learning_rate=0.00001)
except:
    opt = 'rmsprop'
model.compile(loss='categorical_crossentropy', optimizer=opt, metrics=['accuracy'])
print("Model compiled!")

print("\n" + "="*70)
print("Model ready! Now extracting features...")
print("="*70)

# Extract features
audio_file = r"C:\Users\shrin\Music\Jai-Kaal-Mahakaal-Mp3-Song-by-Manan-Bhardwaj(PagalWorldi.com.co).mp3"

print(f"\nLoading audio: {audio_file.split(chr(92))[-1]}")
data, sampling_rate = librosa.load(audio_file, res_type='kaiser_fast', duration=2.5, sr=22050*2, offset=0.5)
mfccs = np.mean(librosa.feature.mfcc(y=data, sr=sampling_rate, n_mfcc=13), axis=0)

featurelive = mfccs
livedf2 = pd.DataFrame(data=featurelive)
livedf2 = livedf2.stack().to_frame().T
twodim = np.expand_dims(livedf2, axis=2)

print(f"Features extracted! Shape: {twodim.shape}")

print("\nMaking prediction...")
livepreds = model.predict(twodim, batch_size=32, verbose=1)

# Results
print("\n" + "="*70)
print("RESULTS")
print("="*70)

livepreds1 = livepreds.argmax(axis=1)
liveabc = livepreds1.astype(int).flatten()

emotions = ['female_angry', 'female_calm', 'female_fearful', 'female_happy', 'female_sad',
            'male_angry', 'male_calm', 'male_fearful', 'male_happy', 'male_sad']

predicted_idx = liveabc[0]
confidence = livepreds[0][predicted_idx]

print(f"\nFile: {audio_file.split(chr(92))[-1]}")
print(f"\n{'='*70}")
print(f"PREDICTED EMOTION: {emotions[predicted_idx].upper()}")
print(f"CONFIDENCE: {confidence*100:.2f}%")
print(f"{'='*70}")

print("\nAll Predictions (sorted by confidence):")
print("-"*70)

sorted_preds = sorted(
    [(emotions[i], float(livepreds[0][i])) for i in range(10)],
    key=lambda x: x[1],
    reverse=True
)

for i, (emo, prob) in enumerate(sorted_preds, 1):
    bar_length = int(prob * 50)
    bar = "#" * bar_length  # Use # instead of unicode block
    marker = ">>>" if i == 1 else "   "
    print(f"{marker} {emo:20s} {prob*100:6.2f}% [{bar}]")

print("="*70)
print("\nYou're now in interactive mode!")
print("You can test other files by running:")
print("  data, sr = librosa.load('your_file.mp3', res_type='kaiser_fast', duration=2.5, sr=22050*2, offset=0.5)")
print("  mfccs = np.mean(librosa.feature.mfcc(y=data, sr=sr, n_mfcc=13), axis=0)")
print("  livedf2 = pd.DataFrame(data=mfccs).stack().to_frame().T")
print("  twodim = np.expand_dims(livedf2, axis=2)")
print("  preds = model.predict(twodim, verbose=0)")
print("  print(emotions[np.argmax(preds[0])])")
print("="*70)

