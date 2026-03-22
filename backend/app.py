from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
import os
import time
import numpy as np
from dotenv import load_dotenv

from preprocessing.preprocessor import Preprocessor
from feature_extraction.feature_extractor import FeatureExtractor
from models.predictor import CholesterolPredictor

load_dotenv()

app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = 'backend/uploads'
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'bmp', 'tiff', 'mp4', 'avi', 'mov', 'mkv'}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB

# Create uploads folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Initialize components
preprocessor = Preprocessor()
feature_extractor = FeatureExtractor()
predictor = CholesterolPredictor()


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'message': 'Cholesterol Prediction API is running'
    }), 200


@app.route('/api/predict', methods=['POST'])
def predict():
    """Main prediction endpoint"""
    start_time = time.time()
    
    try:
        # Check if file is in request
        if 'file' not in request.files:
            return jsonify({
                'status': 'error',
                'message': 'No file provided'
            }), 400
        
        file = request.files['file']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({
                'status': 'error',
                'message': 'No file selected'
            }), 400
        
        # Check file extension
        if not allowed_file(file.filename):
            return jsonify({
                'status': 'error',
                'message': 'File type not allowed. Supported: Images (JPG, PNG) and Videos (MP4, AVI)'
            }), 400
        
        # Save file
        filename = secure_filename(f"{int(time.time())}_{file.filename}")
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Preprocess
        preprocessed_data = preprocessor.preprocess(filepath)
        
        # Extract features
        rgb_features, depth_features, temporal_features = feature_extractor.extract(
            preprocessed_data
        )
        
        # Make prediction
        cholesterol_level, risk_level, confidence = predictor.predict(
            rgb_features, depth_features, temporal_features
        )
        
        # Get recommendations
        recommendations = predictor.get_recommendations(cholesterol_level, risk_level)
        
        # Calculate aggregated feature scores
        rgb_score = np.mean(rgb_features)
        depth_score = np.mean(depth_features)
        temporal_score = np.mean(temporal_features)
        
        # Clean up uploaded file
        os.remove(filepath)
        
        processing_time = time.time() - start_time
        
        response = {
            'status': 'success',
            'cholesterol_level': float(cholesterol_level),
            'risk_level': risk_level,
            'confidence': float(confidence),
            'rgb_features': float(rgb_score),
            'depth_features': float(depth_score),
            'temporal_features': float(temporal_score),
            'processing_time': processing_time,
            'recommendations': recommendations,
            'message': 'Prediction completed successfully'
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        print(f"Error during prediction: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': f'Error processing file: {str(e)}'
        }), 500


@app.route('/api/info', methods=['GET'])
def get_info():
    """Get API information"""
    return jsonify({
        'name': 'Cholesterol Prediction System',
        'version': '1.0.0',
        'description': 'AI-powered cholesterol prediction from medical images and videos',
        'endpoints': {
            'health': '/api/health',
            'predict': '/api/predict',
            'info': '/api/info'
        }
    }), 200


@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large error"""
    return jsonify({
        'status': 'error',
        'message': 'File too large. Maximum size is 50MB.'
    }), 413


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        'status': 'error',
        'message': 'Endpoint not found'
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return jsonify({
        'status': 'error',
        'message': 'Internal server error'
    }), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
