"""
Interactive test - Run this step by step in Python
"""

# Step 1: Load model
print("Step 1: Loading model...")
import librosa
import numpy as np
import pandas as pd

# Try the notebook approach
from keras.models import model_from_json
from keras.optimizers import RMSprop

json_file = open('model.json', 'r')
loaded_model_json = json_file.read()
json_file.close()

loaded_model = model_from_json(loaded_model_json)
loaded_model.load_weights("saved_models/Emotion_Voice_Detection_Model.h5")

opt = RMSprop(lr=0.00001, decay=1e-6)
loaded_model.compile(loss='categorical_crossentropy', optimizer=opt, metrics=['accuracy'])
print("Model loaded!")

# Step 2: Extract features
print("\nStep 2: Extracting features...")
audio_file = r"C:\Users\shrin\Music\Jai-Kaal-Mahakaal-Mp3-Song-by-Manan-Bhardwaj(PagalWorldi.com.co).mp3"

data, sampling_rate = librosa.load(audio_file, res_type='kaiser_fast', duration=2.5, sr=22050*2, offset=0.5)
mfccs = np.mean(librosa.feature.mfcc(y=data, sr=sampling_rate, n_mfcc=13), axis=0)

featurelive = mfccs
livedf2 = pd.DataFrame(data=featurelive)
livedf2 = livedf2.stack().to_frame().T
twodim = np.expand_dims(livedf2, axis=2)

print(f"Features shape: {twodim.shape}")

# Step 3: Predict
print("\nStep 3: Making prediction...")
livepreds = loaded_model.predict(twodim, batch_size=32, verbose=1)

# Step 4: Results
print("\nStep 4: Results")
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
    bar = "█" * bar_length
    marker = ">>>" if i == 1 else "   "
    print(f"{marker} {emo:20s} {prob*100:6.2f}% [{bar}]")

print("="*70)

