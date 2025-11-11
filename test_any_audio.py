"""
Test emotion detection with any audio file
Usage: python test_any_audio.py <path_to_audio_file>
"""

import sys
import os
import librosa
import numpy as np
import pandas as pd
import tensorflow as tf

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

# Supported audio formats
SUPPORTED_FORMATS = ['.wav', '.mp3', '.m4a', '.flac', '.ogg', '.wma', '.aac']


def load_model():
    """Load the pre-trained model."""
    print("Loading model...")
    try:
        model = tf.keras.models.load_model(
            "saved_models/Emotion_Voice_Detection_Model.h5",
            compile=False,
            safe_mode=False
        )
        print("Model loaded successfully!")
        
        # Compile model
        try:
            opt = tf.keras.optimizers.legacy.RMSprop(learning_rate=0.00001)
        except:
            opt = 'rmsprop'
        model.compile(loss='categorical_crossentropy', optimizer=opt, metrics=['accuracy'])
        
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        print("\nNote: If you see model loading errors, try using the Jupyter notebook instead.")
        print("The notebook has working code: final_results_gender_test.ipynb")
        raise


def extract_features(audio_path):
    """Extract MFCC features from any audio file."""
    print(f"Loading audio file: {os.path.basename(audio_path)}")
    
    try:
        # Load audio - librosa handles most formats automatically
        # Parameters match training: duration=2.5s, sr=22050*2, offset=0.5s
        X, sample_rate = librosa.load(
            audio_path,
            res_type='kaiser_fast',
            duration=2.5,
            sr=22050*2,
            offset=0.5
        )
        
        print(f"Audio loaded: {len(X)/sample_rate:.2f} seconds, sample rate: {sample_rate} Hz")
        
        # Extract MFCC features
        mfccs = np.mean(
            librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=13),
            axis=0
        )
        
        # Convert to DataFrame and reshape (same as training)
        feature_df = pd.DataFrame(data=mfccs)
        feature_df = feature_df.stack().to_frame().T
        
        # Get values as 1D array
        feature_array = feature_df.iloc[0].values
        feature_array = np.array(feature_array).flatten()
        
        # Ensure exactly 216 features (pad or trim)
        if len(feature_array) > 216:
            feature_array = feature_array[:216]
        elif len(feature_array) < 216:
            padding = np.zeros(216 - len(feature_array))
            feature_array = np.concatenate([feature_array, padding])
        
        # Reshape to (1, 216) then expand to (1, 216, 1)
        feature_array = feature_array.reshape(1, 216)
        feature_array = np.expand_dims(feature_array, axis=2)
        
        print(f"Features extracted: shape {feature_array.shape}")
        return feature_array
        
    except Exception as e:
        print(f"Error processing audio: {e}")
        import traceback
        traceback.print_exc()
        return None


def predict_emotion(audio_path, model):
    """Predict emotion from audio file."""
    # Extract features
    features = extract_features(audio_path)
    if features is None:
        return None
    
    # Ensure correct shape
    if features.shape != (1, 216, 1):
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
        print("Usage: python test_any_audio.py <audio_file_path>")
        print("\nSupported formats: WAV, MP3, M4A, FLAC, OGG, WMA, AAC")
        print("\nExamples:")
        print("  python test_any_audio.py output10.wav")
        print("  python test_any_audio.py song.mp3")
        print("  python test_any_audio.py \"C:\\Users\\YourName\\Music\\audio.m4a\"")
        sys.exit(1)
    
    audio_path = sys.argv[1]
    
    # Check if file exists
    if not os.path.exists(audio_path):
        print(f"Error: File '{audio_path}' not found!")
        sys.exit(1)
    
    # Check file extension
    file_ext = os.path.splitext(audio_path)[1].lower()
    if file_ext not in SUPPORTED_FORMATS:
        print(f"Warning: File extension '{file_ext}' not in supported list.")
        print(f"Supported: {', '.join(SUPPORTED_FORMATS)}")
        print("Trying anyway (librosa may still support it)...\n")
    
    # Check model files
    if not os.path.exists('saved_models/Emotion_Voice_Detection_Model.h5'):
        print("Error: Model file not found!")
        sys.exit(1)
    
    try:
        # Load model
        model = load_model()
        
        # Predict
        result = predict_emotion(audio_path, model)
        
        if result is None:
            print("Failed to predict emotion.")
            sys.exit(1)
        
        emotion, confidence, all_predictions = result
        
        # Display results
        print("\n" + "="*70)
        print("EMOTION DETECTION RESULTS")
        print("="*70)
        print(f"\nFile: {os.path.basename(audio_path)}")
        print(f"Full path: {audio_path}")
        print(f"\n{'='*70}")
        print(f"PREDICTED EMOTION: {emotion.upper()}")
        print(f"CONFIDENCE: {confidence*100:.2f}%")
        print(f"{'='*70}")
        
        # Show all predictions sorted by confidence
        print("\nAll Predictions (sorted by confidence):")
        print("-"*70)
        
        sorted_predictions = sorted(
            [(EMOTION_LABELS[i], float(all_predictions[i])) for i in range(10)],
            key=lambda x: x[1],
            reverse=True
        )
        
        for i, (label, prob) in enumerate(sorted_predictions, 1):
            bar_length = int(prob * 50)
            bar = "█" * bar_length
            marker = ">>>" if i == 1 else "   "
            print(f"{marker} {label:20s} {prob*100:6.2f}% [{bar}]")
        
        print("="*70 + "\n")
        
    except Exception as e:
        print(f"\nError: {e}")
        print("\nIf you see model loading errors, try:")
        print("1. Use the Jupyter notebook: jupyter notebook")
        print("2. Open: final_results_gender_test.ipynb")
        print("3. Go to 'Live Demo' section")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

