"""
Quick test script - Run this in Python interactive mode or as a script
Usage: python quick_test.py
"""

import librosa
import numpy as np
import pandas as pd
import tensorflow as tf

# Emotion labels
EMOTION_LABELS = {
    0: 'female_angry', 1: 'female_calm', 2: 'female_fearful', 3: 'female_happy', 4: 'female_sad',
    5: 'male_angry', 6: 'male_calm', 7: 'male_fearful', 8: 'male_happy', 9: 'male_sad'
}

def test_audio(audio_file='output10.wav'):
    """Test emotion detection on an audio file."""
    print(f"Testing with: {audio_file}")
    print("="*60)
    
    # Load model
    print("\n1. Loading model...")
    try:
        # Try loading with custom_objects to handle Sequential
        model = tf.keras.models.load_model(
            "saved_models/Emotion_Voice_Detection_Model.h5",
            compile=False,
            custom_objects={'Sequential': tf.keras.Sequential}
        )
        print("   ✓ Model loaded")
    except Exception as e:
        print(f"   ✗ Error: {e}")
        print("\nTrying alternative method...")
        # Alternative: Load weights only
        try:
            with open('model.json', 'r') as f:
                model_json = f.read()
            model = tf.keras.models.model_from_json(model_json)
            model.load_weights("saved_models/Emotion_Voice_Detection_Model.h5")
            print("   ✓ Model loaded (JSON + weights)")
        except Exception as e2:
            print(f"   ✗ Error: {e2}")
            return None
    
    # Compile
    try:
        opt = tf.keras.optimizers.legacy.RMSprop(learning_rate=0.00001)
    except:
        opt = 'rmsprop'
    model.compile(loss='categorical_crossentropy', optimizer=opt, metrics=['accuracy'])
    
    # Extract features
    print("\n2. Extracting features...")
    try:
        X, sr = librosa.load(audio_file, res_type='kaiser_fast', duration=2.5, sr=22050*2, offset=0.5)
        mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sr, n_mfcc=13), axis=0)
        
        df = pd.DataFrame(data=mfccs)
        df = df.stack().to_frame().T
        features = df.iloc[0].values.flatten()[:216].reshape(1, 216, 1)
        
        print(f"   ✓ Features extracted, shape: {features.shape}")
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return None
    
    # Predict
    print("\n3. Making prediction...")
    try:
        predictions = model.predict(features, verbose=0)
        pred_class = np.argmax(predictions[0])
        confidence = predictions[0][pred_class]
        emotion = EMOTION_LABELS[pred_class]
        
        print(f"   ✓ Prediction complete")
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return None
    
    # Results
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"Emotion: {emotion}")
    print(f"Confidence: {confidence*100:.2f}%")
    print("\nAll predictions:")
    for i, label in EMOTION_LABELS.items():
        print(f"  {label:20s}: {predictions[0][i]*100:6.2f}%")
    print("="*60)
    
    return emotion, confidence

if __name__ == "__main__":
    import sys
    audio_file = sys.argv[1] if len(sys.argv) > 1 else 'output10.wav'
    test_audio(audio_file)

