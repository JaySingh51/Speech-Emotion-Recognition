"""
Command-line script to test emotion detection from audio files
Usage: python test_emotion.py <audio_file_path>
"""

import sys
import os

# Import functions from app.py
from app import load_model, extract_features, EMOTION_LABELS
import numpy as np


def predict_emotion_cli(audio_path):
    """Predict emotion from audio file using command line."""
    # Load model
    print("Loading model...")
    model = load_model()
    
    # Extract features
    print(f"\nExtracting features from: {audio_path}")
    features = extract_features(audio_path)
    
    if features is None:
        print("Error: Failed to extract features")
        return None
    
    # Ensure features are exactly 3D: (1, 216, 1)
    while features.ndim > 3:
        features = np.squeeze(features, axis=0)
    
    if features.shape != (1, 216, 1):
        print(f"Warning: Features shape is {features.shape}, reshaping to (1, 216, 1)")
        features = features.flatten()[:216].reshape(1, 216, 1)
    
    print(f"Features shape: {features.shape}")
    
    # Make prediction
    print("\nMaking prediction...")
    predictions = model.predict(features, batch_size=32, verbose=0)
    
    # Get predicted class
    predicted_class = np.argmax(predictions[0])
    confidence = float(predictions[0][predicted_class])
    
    # Get emotion label
    emotion = EMOTION_LABELS[predicted_class]
    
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
    
    # Sort predictions by confidence
    sorted_predictions = sorted(
        [(EMOTION_LABELS[i], float(predictions[0][i])) for i in range(10)],
        key=lambda x: x[1],
        reverse=True
    )
    
    for label, prob in sorted_predictions:
        bar_length = int(prob * 50)  # Scale to 50 chars
        bar = "█" * bar_length
        print(f"{label:20s} {prob*100:6.2f}% [{bar}]")
    
    print("="*60 + "\n")
    
    return emotion, confidence


def main():
    """Main function."""
    if len(sys.argv) < 2:
        print("Usage: python test_emotion.py <audio_file_path>")
        print("\nExample:")
        print("  python test_emotion.py output10.wav")
        print("  python test_emotion.py path/to/your/audio.mp3")
        sys.exit(1)
    
    audio_path = sys.argv[1]
    
    # Check if file exists
    if not os.path.exists(audio_path):
        print(f"Error: File '{audio_path}' not found!")
        sys.exit(1)
    
    # Check if model files exist
    if not os.path.exists('model.json'):
        print("Error: model.json not found!")
        sys.exit(1)
    
    if not os.path.exists('saved_models/Emotion_Voice_Detection_Model.h5'):
        print("Error: Model weights file not found!")
        sys.exit(1)
    
    # Run prediction
    try:
        predict_emotion_cli(audio_path)
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

