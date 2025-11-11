"""
Simple test script - Uses the exact approach from the notebook
Run this in Jupyter or Python interactive mode for best results
"""

import librosa
import numpy as np
import pandas as pd

# This script shows you exactly what to run
# Copy and paste these commands into Python or Jupyter

print("="*70)
print("SIMPLE EMOTION DETECTION TEST")
print("="*70)
print("\nCopy and paste the following code into Python interactive mode")
print("or Jupyter notebook:\n")
print("-"*70)

code = '''
# Step 1: Load model (use the working method from notebook)
import tensorflow as tf
from keras.models import model_from_json

json_file = open('model.json', 'r')
loaded_model_json = json_file.read()
json_file.close()
loaded_model = model_from_json(loaded_model_json)
loaded_model.load_weights("saved_models/Emotion_Voice_Detection_Model.h5")

# Compile
from keras.optimizers import RMSprop
opt = RMSprop(lr=0.00001, decay=1e-6)
loaded_model.compile(loss='categorical_crossentropy', optimizer=opt, metrics=['accuracy'])

# Step 2: Extract features from your audio file
audio_file = r"C:\\Users\\shrin\\Music\\Jai-Kaal-Mahakaal-Mp3-Song-by-Manan-Bhardwaj(PagalWorldi.com.co).mp3"

X, sample_rate = librosa.load(audio_file, res_type='kaiser_fast', duration=2.5, sr=22050*2, offset=0.5)
mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=13), axis=0)

featurelive = mfccs
livedf2 = pd.DataFrame(data=featurelive)
livedf2 = livedf2.stack().to_frame().T
twodim = np.expand_dims(livedf2, axis=2)

# Step 3: Predict
livepreds = loaded_model.predict(twodim, batch_size=32, verbose=1)

# Step 4: Get results
livepreds1 = livepreds.argmax(axis=1)
liveabc = livepreds1.astype(int).flatten()

emotions = ['female_angry', 'female_calm', 'female_fearful', 'female_happy', 'female_sad',
            'male_angry', 'male_calm', 'male_fearful', 'male_happy', 'male_sad']

predicted_idx = liveabc[0]
print(f"\\nPredicted Emotion: {emotions[predicted_idx]}")
print(f"Confidence: {livepreds[0][predicted_idx]*100:.2f}%")
print("\\nAll predictions:")
for i, emo in enumerate(emotions):
    print(f"  {emo:20s}: {livepreds[0][i]*100:6.2f}%")
'''

print(code)
print("-"*70)
print("\nOR use Jupyter Notebook:")
print("1. Run: jupyter notebook")
print("2. Open: final_results_gender_test.ipynb")
print("3. Go to 'Live Demo' section (cell 485+)")
print("4. Change the filename and run the cells")
print("="*70)

