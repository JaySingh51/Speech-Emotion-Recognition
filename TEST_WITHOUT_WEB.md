# Testing Without Web Interface

Here are several ways to test the emotion detection without using the web interface:

## Method 1: Using Python Interactive Mode

1. **Activate virtual environment:**
   ```bash
   venv\Scripts\activate.bat
   ```

2. **Start Python:**
   ```bash
   python
   ```

3. **Run these commands in Python:**
   ```python
   import librosa
   import numpy as np
   import pandas as pd
   import tensorflow as tf
   from tensorflow import keras
   
   # Load model
   model = tf.keras.models.load_model(
       "saved_models/Emotion_Voice_Detection_Model.h5",
       compile=False,
       safe_mode=False
   )
   
   # Compile
   opt = tf.keras.optimizers.legacy.RMSprop(learning_rate=0.00001)
   model.compile(loss='categorical_crossentropy', optimizer=opt, metrics=['accuracy'])
   
   # Extract features
   X, sr = librosa.load('output10.wav', res_type='kaiser_fast', duration=2.5, sr=22050*2, offset=0.5)
   mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sr, n_mfcc=13), axis=0)
   
   df = pd.DataFrame(data=mfccs)
   df = df.stack().to_frame().T
   features = df.iloc[0].values.flatten()[:216].reshape(1, 216, 1)
   
   # Predict
   predictions = model.predict(features, verbose=0)
   pred_class = np.argmax(predictions[0])
   
   # Emotion labels
   emotions = ['female_angry', 'female_calm', 'female_fearful', 'female_happy', 'female_sad',
               'male_angry', 'male_calm', 'male_fearful', 'male_happy', 'male_sad']
   
   print(f"Predicted: {emotions[pred_class]}")
   print(f"Confidence: {predictions[0][pred_class]*100:.2f}%")
   ```

## Method 2: Using Jupyter Notebook

The easiest way is to use the existing notebook:

1. **Open Jupyter:**
   ```bash
   jupyter notebook
   ```

2. **Open `final_results_gender_test.ipynb`**

3. **Navigate to the "Live Demo" section** (around cell 485+)

4. **Run the cells** that load the model and make predictions

## Method 3: Using the Notebook Code Directly

Copy the relevant cells from `final_results_gender_test.ipynb`:

- Cell that loads the model (around line 1852)
- Cell that extracts features from `output10.wav` (around line 2563)
- Cell that makes predictions (around line 2801)

## Method 4: API Endpoint (if server is running)

If the Flask server is running, you can use curl or Python requests:

```bash
curl -X POST -F "file=@output10.wav" http://localhost:5000/predict
```

Or with Python:
```python
import requests

files = {'file': open('output10.wav', 'rb')}
response = requests.post('http://localhost:5000/predict', files=files)
print(response.json())
```

## Troubleshooting Model Loading

If you encounter model loading errors, it's likely due to Keras version incompatibility. The model was saved with Keras 2.0.6, but newer versions may have issues.

**Option A:** Use the Jupyter notebook (recommended - it works there)

**Option B:** Try downgrading Keras:
```bash
pip install keras==2.12.0 tensorflow==2.12.0
```

**Option C:** Use the web interface (it handles the compatibility issues)

## Quick Test

The simplest test is to use the Jupyter notebook's "Live Demo" section, which already has working code for loading the model and making predictions on `output10.wav`.

