# Interactive Mode Guide

## How to Use Interactive Mode

Interactive mode lets you run Python commands one at a time and test multiple audio files without restarting.

## Method 1: Using the Pre-built Script (Easiest)

Run the script with the `-i` flag to drop into interactive mode after execution:

```bash
venv\Scripts\activate.bat
python -i test_interactive.py
```

This will:
1. Load the model
2. Test your audio file
3. Show results
4. Keep you in Python interactive mode to test more files

## Method 2: Start Python Interactive Mode Manually

1. **Activate virtual environment:**
   ```bash
   venv\Scripts\activate.bat
   ```

2. **Start Python:**
   ```bash
   python
   ```

3. **Copy and paste these commands one by one:**

```python
# Import libraries
import librosa
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv1D, Activation, Dropout, MaxPooling1D, Flatten, Dense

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

# Compile
model.compile(loss='categorical_crossentropy', optimizer='rmsprop', metrics=['accuracy'])

# Emotion labels
emotions = ['female_angry', 'female_calm', 'female_fearful', 'female_happy', 'female_sad',
            'male_angry', 'male_calm', 'male_fearful', 'male_happy', 'male_sad']

print("Model loaded! Ready to test audio files.")
```

## Testing Audio Files in Interactive Mode

Once the model is loaded, you can test any audio file:

```python
# Test an audio file
audio_file = r"C:\Users\shrin\Music\your_audio_file.mp3"

# Extract features
data, sr = librosa.load(audio_file, res_type='kaiser_fast', duration=2.5, sr=22050*2, offset=0.5)
mfccs = np.mean(librosa.feature.mfcc(y=data, sr=sr, n_mfcc=13), axis=0)

livedf2 = pd.DataFrame(data=mfccs)
livedf2 = livedf2.stack().to_frame().T
twodim = np.expand_dims(livedf2, axis=2)

# Predict
preds = model.predict(twodim, verbose=0)

# Show results
idx = np.argmax(preds[0])
print(f"\nFile: {audio_file.split(chr(92))[-1]}")
print(f"Predicted Emotion: {emotions[idx]}")
print(f"Confidence: {preds[0][idx]*100:.2f}%")
print("\nAll predictions:")
for i, emo in enumerate(emotions):
    print(f"  {emo:20s}: {preds[0][i]*100:6.2f}%")
```

## Quick Test Function

Create a helper function for easier testing:

```python
def test_audio(file_path):
    """Quick test function for audio files"""
    data, sr = librosa.load(file_path, res_type='kaiser_fast', duration=2.5, sr=22050*2, offset=0.5)
    mfccs = np.mean(librosa.feature.mfcc(y=data, sr=sr, n_mfcc=13), axis=0)
    livedf2 = pd.DataFrame(data=mfccs).stack().to_frame().T
    twodim = np.expand_dims(livedf2, axis=2)
    preds = model.predict(twodim, verbose=0)
    idx = np.argmax(preds[0])
    print(f"\nFile: {file_path.split(chr(92))[-1]}")
    print(f"Emotion: {emotions[idx]}")
    print(f"Confidence: {preds[0][idx]*100:.2f}%")
    return emotions[idx], preds[0][idx]

# Now you can easily test files:
test_audio(r"C:\Users\shrin\Music\song1.mp3")
test_audio(r"C:\Users\shrin\Music\song2.mp3")
```

## Exiting Interactive Mode

Type `exit()` or press `Ctrl+Z` then `Enter` (Windows) to exit.

## Tips

- The model stays loaded in memory, so you can test multiple files quickly
- Use `test_audio()` function for quick testing
- You can modify the code and test different things
- Use `help(function_name)` to see help for any function

