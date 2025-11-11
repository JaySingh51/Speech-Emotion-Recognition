"""
Simple test - Copy and paste this into Python interactive mode
or run: python simple_test.py output10.wav
"""

import sys
import librosa
import numpy as np
import pandas as pd

# Try importing TensorFlow/Keras
try:
    import tensorflow as tf
    from tensorflow import keras
except ImportError:
    print("Error: TensorFlow not installed")
    sys.exit(1)

# Emotion labels
EMOTIONS = ['female_angry', 'female_calm', 'female_fearful', 'female_happy', 'female_sad',
            'male_angry', 'male_calm', 'male_fearful', 'male_happy', 'male_sad']

def test(audio_file='output10.wav'):
    print(f"\nTesting: {audio_file}")
    print("-" * 50)
    
    # Load model
    print("Loading model...")
    try:
        model = tf.keras.models.load_model(
            "saved_models/Emotion_Voice_Detection_Model.h5",
            compile=False
        )
        print("Model loaded!")
    except Exception as e:
        print(f"Model loading failed: {e}")
        print("\nTIP: Use Jupyter notebook instead - it has working code!")
        print("Run: jupyter notebook")
        print("Then open: final_results_gender_test.ipynb")
        print("Go to 'Live Demo' section")
        return
    
    # Compile
    try:
        opt = tf.keras.optimizers.legacy.RMSprop(learning_rate=0.00001)
    except:
        opt = 'rmsprop'
    model.compile(loss='categorical_crossentropy', optimizer=opt, metrics=['accuracy'])
    
    # Extract features
    print("Extracting features...")
    X, sr = librosa.load(audio_file, res_type='kaiser_fast', duration=2.5, sr=22050*2, offset=0.5)
    mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sr, n_mfcc=13), axis=0)
    df = pd.DataFrame(data=mfccs)
    df = df.stack().to_frame().T
    features = df.iloc[0].values.flatten()[:216].reshape(1, 216, 1)
    print(f"Features shape: {features.shape}")
    
    # Predict
    print("Predicting...")
    preds = model.predict(features, verbose=0)
    idx = np.argmax(preds[0])
    
    # Results
    print("\n" + "=" * 50)
    print(f"Result: {EMOTIONS[idx]}")
    print(f"Confidence: {preds[0][idx]*100:.2f}%")
    print("=" * 50)
    print("\nAll predictions:")
    for i, emo in enumerate(EMOTIONS):
        print(f"  {emo:20s}: {preds[0][i]*100:6.2f}%")

if __name__ == "__main__":
    audio = sys.argv[1] if len(sys.argv) > 1 else 'output10.wav'
    test(audio)

