"""
Standalone command-line script for emotion detection
Usage: python predict_cli.py <audio_file_path>
"""

import sys
import os
import librosa
import numpy as np
import pandas as pd
import json

# Import TensorFlow/Keras
import tensorflow as tf
from tensorflow import keras

# Emotion labels
EMOTION_LABELS = {
    0: 'female_angry',
    1: 'female_calm',
    2: 'female_fearful',
    3: 'female_happy',
    4: 'female_sad',
    5: 'male_angry',
    6: 'male_calm',
    7: 'male_fearful',
    8: 'male_happy',
    9: 'male_sad'
}


def load_model():
    """Load the pre-trained model."""
    try:
        # Try loading directly from H5 file
        print("Loading model from H5 file...")
        model = tf.keras.models.load_model(
            "saved_models/Emotion_Voice_Detection_Model.h5",
            compile=False,
            safe_mode=False
        )
        print("Model loaded successfully!")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        print("\nTrying alternative loading method...")
        raise


def extract_features(audio_path):
    """Extract MFCC features from audio file."""
    try:
        # Load audio with same parameters as training
        X, sample_rate = librosa.load(
            audio_path,
            res_type='kaiser_fast',
            duration=2.5,
            sr=22050*2,
            offset=0.5
        )
        
        # Extract MFCC features
        mfccs = np.mean(
            librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=13),
            axis=0
        )
        
        # Convert to DataFrame and reshape (same as notebook)
        feature_df = pd.DataFrame(data=mfccs)
        feature_df = feature_df.stack().to_frame().T
        
        # Get values as 1D array
        feature_array = feature_df.iloc[0].values
        feature_array = np.array(feature_array).flatten()
        
        # Ensure exactly 216 features
        if len(feature_array) > 216:
            feature_array = feature_array[:216]
        elif len(feature_array) < 216:
            padding = np.zeros(216 - len(feature_array))
            feature_array = np.concatenate([feature_array, padding])
        
        # Reshape to (1, 216)
        feature_array = feature_array.reshape(1, 216)
        
        # Expand dimensions for model input: (1, 216, 1)
        feature_array = np.expand_dims(feature_array, axis=2)
        
        print(f"Feature shape: {feature_array.shape}")
        return feature_array
    except Exception as e:
        print(f"Error extracting features: {e}")
        import traceback
        traceback.print_exc()
        return None


def predict_emotion(audio_path):
    """Predict emotion from audio file."""
    # Load model
    model = load_model()
    
    # Compile model
    try:
        opt = tf.keras.optimizers.RMSprop(learning_rate=0.00001)
    except:
        opt = tf.keras.optimizers.legacy.RMSprop(learning_rate=0.00001)
    
    model.compile(loss='categorical_crossentropy', optimizer=opt, metrics=['accuracy'])
    
    # Extract features
    print(f"\nExtracting features from: {os.path.basename(audio_path)}")
    features = extract_features(audio_path)
    
    if features is None:
        return None
    
    # Ensure correct shape
    if features.shape != (1, 216, 1):
        print(f"Reshaping from {features.shape} to (1, 216, 1)")
        features = features.flatten()[:216].reshape(1, 216, 1)
    
    # Make prediction
    print("Making prediction...")
    predictions = model.predict(features, batch_size=1, verbose=0)
    
    # Get results
    predicted_class = np.argmax(predictions[0])
    confidence = float(predictions[0][predicted_class])
    emotion = EMOTION_LABELS[predicted_class]
    
    return emotion, confidence, predictions[0]


def main():
    """Main function."""
    if len(sys.argv) < 2:
        print("Usage: python predict_cli.py <audio_file_path>")
        print("\nExample:")
        print("  python predict_cli.py output10.wav")
        print("  python predict_cli.py path/to/your/audio.mp3")
        sys.exit(1)
    
    audio_path = sys.argv[1]
    
    if not os.path.exists(audio_path):
        print(f"Error: File '{audio_path}' not found!")
        sys.exit(1)
    
    if not os.path.exists('saved_models/Emotion_Voice_Detection_Model.h5'):
        print("Error: Model file not found!")
        sys.exit(1)
    
    try:
        result = predict_emotion(audio_path)
        
        if result is None:
            print("Failed to predict emotion.")
            sys.exit(1)
        
        emotion, confidence, all_predictions = result
        
        # Display results
        print("\n" + "="*60)
        print("EMOTION DETECTION RESULTS")
        print("="*60)
        print(f"\nFile: {os.path.basename(audio_path)}")
        print(f"\nPredicted Emotion: {emotion}")
        print(f"Confidence: {confidence*100:.2f}%")
        
        # Show all predictions
        print("\n" + "-"*60)
        print("All Predictions (sorted by confidence):")
        print("-"*60)
        
        sorted_predictions = sorted(
            [(EMOTION_LABELS[i], float(all_predictions[i])) for i in range(10)],
            key=lambda x: x[1],
            reverse=True
        )
        
        for label, prob in sorted_predictions:
            bar_length = int(prob * 50)
            bar = "█" * bar_length
            print(f"{label:20s} {prob*100:6.2f}% [{bar}]")
        
        print("="*60 + "\n")
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

