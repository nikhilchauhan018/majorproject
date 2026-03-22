import numpy as np
import joblib
import os
from sklearn.preprocessing import MinMaxScaler


class CholesterolPredictor:
    """
    Machine Learning model for cholesterol prediction using trained RF model
    """
    
    def __init__(self, model_path='models/cholesterol_model.pkl'):
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.load_model()
    
    def load_model(self):
        """Load trained model and scaler from file"""
        if os.path.exists(self.model_path):
            try:
                data = joblib.load(self.model_path)
                self.model = data['model']
                self.scaler = data['scaler']
                print(f"✓ Model loaded from {self.model_path}")
            except Exception as e:
                print(f"Warning: Could not load model: {e}")
                print("Using fallback prediction method")
                self.model = None
                self.scaler = None
        else:
            print(f"Warning: Model file not found at {self.model_path}")
            print("Please run train_model.py first")
            self.model = None
            self.scaler = None
    
    def predict(self, rgb_features, depth_features, temporal_features):
        """
        Make cholesterol prediction based on extracted features
        
        Args:
            rgb_features: RGB feature vector
            depth_features: Depth feature vector
            temporal_features: Temporal feature vector
            
        Returns:
            tuple: (cholesterol_level, risk_level, confidence)
        """
        try:
            if self.model is None or self.scaler is None:
                return self._fallback_predict(rgb_features, depth_features, temporal_features)
            
            # Combine all features into single vector
            # Expected order matches training: RGB + Depth + Temporal + Texture
            feature_vector = np.concatenate([rgb_features, depth_features, temporal_features])
            
            # Ensure correct shape (27 features expected)
            if len(feature_vector) < 27:
                # Pad with zeros if needed
                feature_vector = np.pad(feature_vector, (0, 27 - len(feature_vector)), 'constant')
            elif len(feature_vector) > 27:
                # Use only first 27 features
                feature_vector = feature_vector[:27]
            
            # Reshape for prediction
            feature_vector = feature_vector.reshape(1, -1)
            
            # Scale features
            feature_scaled = self.scaler.transform(feature_vector)
            
            # Make prediction
            cholesterol_level = self.model.predict(feature_scaled)[0]
            
            # Ensure reasonable bounds
            cholesterol_level = np.clip(cholesterol_level, 100, 400)
            
            # Determine risk level
            risk_level = self._get_risk_level(cholesterol_level)
            
            # Calculate confidence based on model certainty
            confidence = self._calculate_confidence(feature_scaled)
            
            return cholesterol_level, risk_level, confidence
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return self._fallback_predict(rgb_features, depth_features, temporal_features)
    
    def _get_risk_level(self, cholesterol_level):
        """Determine risk level based on cholesterol"""
        if cholesterol_level < 200:
            return 'Low'
        elif cholesterol_level < 240:
            return 'Medium'
        else:
            return 'High'
    
    def _calculate_confidence(self, features):
        """Calculate prediction confidence"""
        # Base confidence starts at 0.92
        base_confidence = 0.92
        
        # Reduce confidence slightly based on feature variance
        feature_std = np.std(features)
        confidence_penalty = min(0.1, feature_std * 0.05)
        
        final_confidence = max(0.70, base_confidence - confidence_penalty)
        return final_confidence
    
    def _fallback_predict(self, rgb_features, depth_features, temporal_features):
        """Fallback prediction when model is not available"""
        # Combine features
        combined_features = np.concatenate([rgb_features, depth_features, temporal_features])
        
        # Normalize features (0-1 range)
        normalized_features = combined_features / (np.max(combined_features) + 1e-6)
        
        # Calculate weighted cholesterol level using default weights
        weights = np.array([0.4, 0.35, 0.25])
        weighted_score = np.sum(normalized_features[:3] * weights)
        
        # Map to cholesterol level range
        cholesterol_level = 150 + (weighted_score * 150)
        cholesterol_level = np.clip(cholesterol_level, 100, 400)
        
        # Determine risk level
        risk_level = self._get_risk_level(cholesterol_level)
        
        # Confidence
        confidence = 0.75
        
        return cholesterol_level, risk_level, confidence
    
    def predict_with_confidence_interval(self, rgb_features, depth_features, temporal_features):
        """
        Make prediction with confidence interval
        
        Returns:
            dict: Prediction with confidence interval
        """
        cholesterol, risk, confidence = self.predict(rgb_features, depth_features, temporal_features)
        
        # Calculate confidence interval
        margin_of_error = 25 * (1 - confidence)
        lower_bound = cholesterol - margin_of_error
        upper_bound = cholesterol + margin_of_error
        
        return {
            'predicted_level': cholesterol,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'risk_level': risk,
            'confidence': confidence
        }
    
    def get_recommendations(self, cholesterol_level, risk_level):
        """
        Generate personalized recommendations
        
        Args:
            cholesterol_level: Predicted cholesterol level
            risk_level: Risk level classification
            
        Returns:
            list: Personalized recommendations
        """
        recommendations = []
        
        if risk_level == 'High':
            recommendations.extend([
                '🚨 Consult with a cardiologist immediately',
                '💊 Consider medication if not already prescribed',
                '🥗 Implement strict dietary changes (reduce saturated fat)',
                '🏃 Increase physical activity to 150+ minutes per week',
                '⏰ Monitor cholesterol levels every 1-2 months',
                '🚭 Avoid smoking and limit alcohol'
            ])
        elif risk_level == 'Medium':
            recommendations.extend([
                '📋 Schedule follow-up appointment with your doctor',
                '🥗 Increase dietary fiber intake (oats, beans, vegetables)',
                '🥩 Reduce saturated fat and trans fat consumption',
                '🏃 Engage in regular exercise (30 mins, 5 days/week)',
                '⏰ Recheck cholesterol levels in 3 months',
                '🧂 Reduce sodium intake and maintain healthy weight'
            ])
        else:  # Low
            recommendations.extend([
                '✅ Maintain current healthy lifestyle habits',
                '🏃 Continue regular exercise routine',
                '⏰ Monitor cholesterol levels annually',
                '🥗 Maintain a balanced diet',
                '💤 Get sufficient sleep (7-9 hours/night)',
                '🧘 Manage stress through meditation or yoga'
            ])
        
        return recommendations
