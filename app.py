"""
Speech Emotion Analyzer - Web Application
Flask web interface for emotion detection from audio files.
"""

from flask import Flask, render_template, request, jsonify
import os
import librosa
import numpy as np
import pandas as pd
from werkzeug.utils import secure_filename

# Import model loading functions
try:
    from keras.models import model_from_json, load_model as keras_load_model
    from keras.layers import Conv1D, Activation, Dropout, MaxPooling1D, Flatten, Dense
    from keras import Sequential
except ImportError:
    from tensorflow.keras.models import model_from_json, load_model as keras_load_model
    from tensorflow.keras.layers import Conv1D, Activation, Dropout, MaxPooling1D, Flatten, Dense
    from tensorflow.keras import Sequential
try:
    from keras.optimizers import RMSprop
except ImportError:
    try:
        from tensorflow.keras.optimizers import RMSprop
    except ImportError:
        from tensorflow.keras.optimizers.legacy import RMSprop

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'wav', 'mp3', 'm4a', 'flac', 'ogg'}

# Create uploads directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Emotion labels mapping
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

# Global model variable (loaded once at startup)
model = None


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def load_model():
    """Load the pre-trained model from JSON and weights."""
    global model
    if model is not None:
        return model
    
    try:
        # Use TensorFlow's load_model which handles Keras 2.x models better
        import tensorflow as tf
        
        # Try loading directly from H5 file with TensorFlow
        try:
            print("Attempting to load model from H5 file...")
            loaded_model = tf.keras.models.load_model(
                "saved_models/Emotion_Voice_Detection_Model.h5",
                compile=False,
                safe_mode=False  # Disable safe mode for older models
            )
            print("Model loaded directly from H5 file")
        except Exception as e1:
            print(f"Direct H5 load failed: {e1}")
            print("Trying JSON + weights approach...")
            
            # Fallback: Load model architecture from JSON
            with open('model.json', 'r') as json_file:
                loaded_model_json = json_file.read()
            
            # Try loading with model_from_json - need to handle Keras 2.x to 3.x conversion
            try:
                # Parse JSON and fix batch_input_shape for Keras 3.x compatibility
                import json as json_lib
                model_config = json_lib.loads(loaded_model_json)
                
                # Fix the first layer's batch_input_shape if needed
                if 'config' in model_config and len(model_config['config']) > 0:
                    first_layer = model_config['config'][0]
                    if 'config' in first_layer and 'batch_input_shape' in first_layer['config']:
                        # Ensure batch_input_shape is [None, 216, 1] not [null, 216, 1]
                        batch_shape = first_layer['config']['batch_input_shape']
                        if batch_shape[0] is None or (isinstance(batch_shape[0], str) and batch_shape[0] == 'null'):
                            first_layer['config']['batch_input_shape'] = [None, 216, 1]
                
                # Convert back to JSON string
                fixed_json = json_lib.dumps(model_config)
                
                # Try loading with fixed JSON
                loaded_model = tf.keras.models.model_from_json(fixed_json)
                print("Model architecture loaded from JSON (with fixes)")
            except Exception as e2:
                print(f"JSON load failed: {e2}")
                # Try original JSON
                try:
                    loaded_model = tf.keras.models.model_from_json(loaded_model_json)
                    print("Model architecture loaded from JSON (original)")
                except Exception as e2b:
                    # Last resort: try with custom objects
                    try:
                        loaded_model = tf.keras.models.model_from_json(
                            loaded_model_json,
                            custom_objects={'Sequential': tf.keras.Sequential}
                        )
                        print("Model loaded with custom objects")
                    except Exception as e3:
                        print(f"All loading methods failed: {e3}")
                        raise e3
            
            # Load weights
            try:
                loaded_model.load_weights("saved_models/Emotion_Voice_Detection_Model.h5")
                print("Weights loaded successfully")
            except Exception as e4:
                print(f"Warning: Could not load weights: {e4}")
        
        # Compile model
        try:
            # Try new API first
            opt = tf.keras.optimizers.RMSprop(learning_rate=0.00001)
        except:
            try:
                # Try legacy API
                opt = tf.keras.optimizers.legacy.RMSprop(learning_rate=0.00001)
            except:
                # Fallback to basic RMSprop
                opt = 'rmsprop'
        
        loaded_model.compile(loss='categorical_crossentropy', optimizer=opt, metrics=['accuracy'])
        
        model = loaded_model
        print("Model loaded and compiled successfully!")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        import traceback
        traceback.print_exc()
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
        # This matches: livedf2 = pd.DataFrame(data=featurelive)
        #              livedf2 = livedf2.stack().to_frame().T
        feature_df = pd.DataFrame(data=mfccs)
        feature_df = feature_df.stack().to_frame().T
        
        # Convert to numpy array - get values and flatten completely
        # Use to_numpy() to avoid MultiIndex dimension issues
        try:
            feature_array = feature_df.to_numpy().flatten()
        except:
            feature_array = np.array(feature_df.values, dtype=np.float32).flatten()
        
        # Force to 1D array
        feature_array = np.asarray(feature_array, dtype=np.float32)
        feature_array = feature_array.flatten()
        
        # Ensure exactly 216 features
        if len(feature_array) > 216:
            feature_array = feature_array[:216]
        elif len(feature_array) < 216:
            padding = np.zeros(216 - len(feature_array), dtype=np.float32)
            feature_array = np.concatenate([feature_array, padding])
        
        # Directly reshape to final shape (1, 216, 1) - don't use expand_dims
        # This avoids any dimension issues
        feature_array = feature_array.reshape(1, 216, 1)
        
        # Final check - must be exactly (1, 216, 1) and 3D
        if feature_array.ndim != 3:
            feature_array = feature_array.flatten()[:216].reshape(1, 216, 1)
        if feature_array.shape != (1, 216, 1):
            feature_array = feature_array.flatten()[:216].reshape(1, 216, 1)
        
        print(f"Final feature shape: {feature_array.shape}, ndim: {feature_array.ndim}, dtype: {feature_array.dtype}")
        
        return feature_array
    except Exception as e:
        print(f"Error extracting features: {e}")
        import traceback
        traceback.print_exc()
        return None


def predict_emotion(audio_path):
    """Predict emotion from an audio file."""
    if model is None:
        load_model()
    
    # Extract features
    features = extract_features(audio_path)
    if features is None:
        return None, None, None
    
    # Force correct shape - completely flatten and reshape to ensure (1, 216, 1)
    # Make a copy to avoid any view issues
    features = np.array(features, copy=True, dtype=np.float32)
    
    # Completely flatten to 1D
    features_flat = features.flatten()
    
    # Take exactly 216 values
    if len(features_flat) >= 216:
        features_flat = features_flat[:216]
    else:
        # Pad if needed
        padding = np.zeros(216 - len(features_flat), dtype=np.float32)
        features_flat = np.concatenate([features_flat, padding])
    
    # Reshape directly to (1, 216, 1) - the exact shape the model expects
    features = features_flat.reshape(1, 216, 1)
    
    # Verify shape
    assert features.shape == (1, 216, 1), f"Shape must be (1, 216, 1), got {features.shape}"
    assert features.ndim == 3, f"Must be 3D, got {features.ndim}D"
    
    print(f"Features shape before prediction: {features.shape}, ndim: {features.ndim}, dtype: {features.dtype}")
    
    # Make prediction - ensure we pass exactly what the model expects
    try:
        predictions = model.predict(features, batch_size=1, verbose=0)
    except Exception as e:
        print(f"Prediction error: {e}")
        print(f"Features info - shape: {features.shape}, ndim: {features.ndim}, dtype: {features.dtype}")
        print(f"Features min/max: {features.min()}, {features.max()}")
        raise
    
    # Get predicted class
    predicted_class = np.argmax(predictions[0])
    confidence = float(predictions[0][predicted_class])
    
    # Get emotion label
    emotion = EMOTION_LABELS[predicted_class]
    
    # Get all predictions as dictionary
    all_predictions = {}
    for i, label in EMOTION_LABELS.items():
        all_predictions[label] = float(predictions[0][i])
    
    return emotion, confidence, all_predictions


@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handle audio file upload and prediction."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Allowed: wav, mp3, m4a, flac, ogg'}), 400
    
    filepath = None
    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Make prediction
        emotion, confidence, all_predictions = predict_emotion(filepath)
        
        if emotion is None:
            return jsonify({'error': 'Failed to process audio file'}), 500
        
        # Clean up uploaded file
        if os.path.exists(filepath):
            os.remove(filepath)
        
        # Format response
        gender = 'male' if 'male' in emotion else 'female'
        emotion_type = emotion.split('_')[1]
        
        return jsonify({
            'success': True,
            'emotion': emotion,
            'emotion_type': emotion_type,
            'gender': gender,
            'confidence': confidence,
            'confidence_percent': round(confidence * 100, 2),
            'all_predictions': all_predictions
        })
    
    except Exception as e:
        # Clean up on error
        if filepath and os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({'error': f'Error processing file: {str(e)}'}), 500


@app.route('/health')
def health():
    """Health check endpoint."""
    try:
        if model is None:
            load_model()
        return jsonify({'status': 'healthy', 'model_loaded': model is not None})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


if __name__ == '__main__':
    # Load model before starting server
    print("\n" + "="*50)
    print("Speech Emotion Analyzer - Web Interface")
    print("="*50)
    print("\nLoading model...")
    try:
        load_model()
    except Exception as e:
        print(f"Warning: Could not load model: {e}")
        print("Model will be loaded on first prediction request.")
    
    print("\nStarting server...")
    print("Open your browser and navigate to: http://localhost:5000")
    print("\nPress CTRL+C to stop the server\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)

