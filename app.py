"""
Fake News Detection Flask API

This application provides a REST API and web interface for detecting fake news
using a trained Logistic Regression model with TF-IDF features.
"""

import os
import re
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import numpy as np
from typing import Dict, Any

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Global variables for model and vectorizer
model = None
vectorizer = None
model_loaded = False


def preprocess_text(text: str) -> str:
    """
    Preprocess text by converting to lowercase, removing special characters,
    and normalizing whitespace.
    
    Args:
        text: Raw text string
        
    Returns:
        Preprocessed text string
    """
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters and digits, keep only letters and spaces
    text = re.sub(r'[^a-z\s]', ' ', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def load_models() -> bool:
    """
    Load the trained model and vectorizer from disk.
    
    Returns:
        True if models loaded successfully, False otherwise
    """
    global model, vectorizer, model_loaded
    
    try:
        model_path = 'models/fake_news_model.pkl'
        vectorizer_path = 'models/vectorizer.pkl'
        
        if not os.path.exists(model_path):
            print(f"❌ ERROR: Model file not found at {model_path}")
            print("Please train the model first by running: python train_model.py")
            return False
            
        if not os.path.exists(vectorizer_path):
            print(f"❌ ERROR: Vectorizer file not found at {vectorizer_path}")
            print("Please train the model first by running: python train_model.py")
            return False
        
        # Load model and vectorizer
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        
        model_loaded = True
        print("✓ Model and vectorizer loaded successfully!")
        print(f"✓ Model: Logistic Regression")
        print(f"✓ Features: {len(vectorizer.get_feature_names_out())} TF-IDF features")
        
        return True
        
    except Exception as e:
        print(f"❌ ERROR loading models: {e}")
        import traceback
        traceback.print_exc()
        return False


@app.route('/', methods=['GET'])
def index():
    """
    Render the main web interface.
    """
    return render_template('index.html')


@app.route('/api/health', methods=['GET'])
def health_check() -> Dict[str, Any]:
    """
    Health check endpoint to verify API status and model availability.
    
    Returns:
        JSON response with status and model_loaded flag
    """
    return jsonify({
        'status': 'ok',
        'model_loaded': model_loaded,
        'message': 'API is running' if model_loaded else 'Model not loaded'
    }), 200


@app.route('/api/predict', methods=['POST'])
def predict() -> Dict[str, Any]:
    """
    Predict whether a news article is fake or real.
    
    Expected JSON payload:
        {
            "text": "News article text to analyze"
        }
    
    Returns:
        JSON response with prediction, confidence scores, and label
    """
    try:
        # Check if model is loaded
        if not model_loaded:
            return jsonify({
                'error': 'Model not loaded. Please train the model first.',
                'message': 'Run: python train_model.py'
            }), 500
        
        # Get request data
        data = request.get_json()
        
        if not data:
            return jsonify({
                'error': 'Invalid request',
                'message': 'Request body must be JSON'
            }), 400
        
        # Validate input
        if 'text' not in data:
            return jsonify({
                'error': 'Missing required field',
                'message': 'Request must include "text" field'
            }), 400
        
        text = data['text']
        
        if not text or not isinstance(text, str):
            return jsonify({
                'error': 'Invalid input',
                'message': 'Text must be a non-empty string'
            }), 400
        
        if len(text.strip()) < 10:
            return jsonify({
                'error': 'Invalid input',
                'message': 'Text must be at least 10 characters long'
            }), 400
        
        # Preprocess text
        processed_text = preprocess_text(text)
        
        if not processed_text:
            return jsonify({
                'error': 'Invalid input',
                'message': 'Text contains no valid content after preprocessing'
            }), 400
        
        # Transform text using vectorizer
        text_tfidf = vectorizer.transform([processed_text])
        
        # Make prediction
        prediction = model.predict(text_tfidf)[0]
        
        # Get probability scores
        probabilities = model.predict_proba(text_tfidf)[0]
        
        # probabilities[0] is probability of class 0 (FAKE)
        # probabilities[1] is probability of class 1 (REAL)
        fake_confidence = float(probabilities[0] * 100)
        real_confidence = float(probabilities[1] * 100)
        
        # Prepare response
        result = {
            'prediction': 'REAL' if prediction == 1 else 'FAKE',
            'label': int(prediction),
            'confidence': {
                'fake': round(fake_confidence, 2),
                'real': round(real_confidence, 2)
            }
        }
        
        return jsonify(result), 200
        
    except Exception as e:
        print(f"❌ ERROR in prediction: {e}")
        import traceback
        traceback.print_exc()
        
        return jsonify({
            'error': 'Prediction failed',
            'message': str(e)
        }), 500


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({
        'error': 'Not found',
        'message': 'The requested endpoint does not exist'
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    return jsonify({
        'error': 'Internal server error',
        'message': 'An unexpected error occurred'
    }), 500


if __name__ == '__main__':
    print("\n" + "="*60)
    print("FAKE NEWS DETECTION API")
    print("="*60 + "\n")
    
    # Load models on startup
    if load_models():
        print("\n" + "="*60)
        print("Starting Flask server...")
        print("API running at: http://localhost:5000")
        print("Web interface: http://localhost:5000")
        print("Health check: http://localhost:5000/api/health")
        print("="*60 + "\n")
        
        app.run(host='0.0.0.0', port=5000, debug=True)
    else:
        print("\n❌ Failed to load models. Please train the model first.")
        print("Run: python train_model.py")
