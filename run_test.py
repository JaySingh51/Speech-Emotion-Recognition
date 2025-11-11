"""
Run emotion detection test - This will execute all steps automatically
"""

import librosa
import numpy as np
import pandas as pd

# Import Keras/TensorFlow with compatibility handling
try:
    from keras.models import model_from_json, Sequential
    from keras.optimizers import RMSprop
    from keras.layers import Conv1D, Activation, Dropout, MaxPooling1D, Flatten, Dense
except ImportError:
    from tensorflow.keras.models import model_from_json, Sequential
    from tensorflow.keras.optimizers import RMSprop
    from tensorflow.keras.layers import Conv1D, Activation, Dropout, MaxPooling1D, Flatten, Dense

print("="*70)
print("EMOTION DETECTION TEST")
print("="*70)

# Step 1: Load model
print("\n[1/4] Loading model...")
try:
    json_file = open('model.json', 'r')
    loaded_model_json = json_file.read()
    json_file.close()
    
    # Use custom_objects to handle Sequential
    loaded_model = model_from_json(
        loaded_model_json,
        custom_objects={'Sequential': Sequential}
    )
    loaded_model.load_weights("saved_models/Emotion_Voice_Detection_Model.h5")
    
    try:
        opt = RMSprop(lr=0.00001, decay=1e-6)
    except TypeError:
        opt = RMSprop(learning_rate=0.00001)
    
    loaded_model.compile(loss='categorical_crossentropy', optimizer=opt, metrics=['accuracy'])
    print("   [OK] Model loaded successfully!")
except Exception as e:
    print(f"   [ERROR] Error loading model: {e}")
    print("\nTrying alternative loading method...")
    try:
        import tensorflow as tf
        loaded_model = tf.keras.models.load_model(
            "saved_models/Emotion_Voice_Detection_Model.h5",
            compile=False,
            safe_mode=False
        )
        opt = tf.keras.optimizers.legacy.RMSprop(learning_rate=0.00001)
        loaded_model.compile(loss='categorical_crossentropy', optimizer=opt, metrics=['accuracy'])
        print("   [OK] Model loaded using TensorFlow!")
    except Exception as e2:
        print(f"   [ERROR] Alternative method also failed: {e2}")
        import traceback
        traceback.print_exc()
        exit(1)

# Step 2: Extract features
print("\n[2/4] Extracting features from audio file...")
audio_file = r"C:\Users\shrin\Music\Jai-Kaal-Mahakaal-Mp3-Song-by-Manan-Bhardwaj(PagalWorldi.com.co).mp3"

try:
    X, sample_rate = librosa.load(audio_file, res_type='kaiser_fast', duration=2.5, sr=22050*2, offset=0.5)
    mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=13), axis=0)
    
    featurelive = mfccs
    livedf2 = pd.DataFrame(data=featurelive)
    livedf2 = livedf2.stack().to_frame().T
    twodim = np.expand_dims(livedf2, axis=2)
    
    print(f"   [OK] Features extracted! Shape: {twodim.shape}")
except Exception as e:
    print(f"   [ERROR] Error extracting features: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# Step 3: Predict
print("\n[3/4] Making prediction...")
try:
    livepreds = loaded_model.predict(twodim, batch_size=32, verbose=0)
    print("   [OK] Prediction complete!")
except Exception as e:
    print(f"   [ERROR] Error during prediction: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# Step 4: Display results
print("\n[4/4] Results:")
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

# Sort predictions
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

print("="*70 + "\n")

