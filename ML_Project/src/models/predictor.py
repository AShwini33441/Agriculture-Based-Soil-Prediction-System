"""
Soil Predictor Module
Uses trained models to predict soil properties and crop yields
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Dict, List, Optional, Union


class SoilPredictor:
    """Predict soil properties and crop yields using trained models"""
    
    def __init__(self, model_path: Optional[str] = None, model_name: str = 'Random Forest'):
        self.model = None
        self.model_name = model_name
        self.feature_names = [
            'N', 'P', 'K', 'pH', 'EC', 'OC', 'S', 'Zn', 'Fe', 'Cu', 'Mn', 'B'
        ]
        
        if model_path:
            self.load_model(model_path)
    
    def load_model(self, filepath: str):
        """Load a trained model from disk"""
        self.model = joblib.load(filepath)
        print(f"Loaded model from {filepath}")
    
    def predict(self, features: Union[np.ndarray, pd.DataFrame, List]) -> Dict:
        """Predict crop yield or soil property"""
        if self.model is None:
            raise ValueError("No model loaded. Load a model first.")
        
        # Convert to numpy array
        if isinstance(features, pd.DataFrame):
            X = features[self.feature_names].values
        elif isinstance(features, list):
            X = np.array(features).reshape(1, -1)
        else:
            X = features.reshape(1, -1) if len(features.shape) == 1 else features
        
        # Make prediction
        prediction = self.model.predict(X)
        
        return {
            'predicted_yield': float(prediction[0]) if len(prediction) == 1 else prediction.tolist(),
            'model_used': self.model_name,
            'confidence': self._get_confidence(prediction)
        }
    
    def predict_batch(self, features: np.ndarray) -> np.ndarray:
        """Predict for multiple samples"""
        if self.model is None:
            raise ValueError("No model loaded. Load a model first.")
        
        return self.model.predict(features)
    
    def _get_confidence(self, prediction: np.ndarray) -> str:
        """Estimate prediction confidence based on value range"""
        pred_value = prediction[0] if len(prediction) == 1 else np.mean(prediction)
        
        if pred_value > 0.8:
            return "High"
        elif pred_value > 0.5:
            return "Medium"
        else:
            return "Low"
    
    def predict_soil_properties(self, input_features: Dict) -> Dict:
        """Predict individual soil properties"""
        # This would require separate models for each property
        # Simplified version returns overall prediction
        
        required_features = ['N', 'P', 'K', 'pH', 'EC', 'OC', 'S', 'Zn', 'Fe', 'Cu', 'Mn', 'B']
        
        # Check if all required features are present
        missing = [f for f in required_features if f not in input_features]
        if missing:
            raise ValueError(f"Missing features: {missing}")
        
        # Create feature vector
        feature_vector = [input_features[f] for f in required_features]
        
        # Make prediction
        result = self.predict(feature_vector)
        
        return {
            'input_properties': input_features,
            'predicted_yield': result['predicted_yield'],
            'model_used': result['model_used'],
            'confidence': result['confidence']
        }
    
    def get_feature_contribution(self, input_features: Dict) -> pd.DataFrame:
        """Get feature contribution to prediction"""
        if self.model is None:
            raise ValueError("No model loaded.")
        
        if not hasattr(self.model, 'feature_importances_'):
            return pd.DataFrame()
        
        # Create feature vector
        feature_vector = [input_features.get(f, 0) for f in self.feature_names]
        
        # Get importance
        importance = self.model.feature_importances_
        
        contribution_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': importance,
            'Input_Value': feature_vector,
            'Contribution': np.array(feature_vector) * importance
        }).sort_values('Contribution', ascending=False)
        
        return contribution_df


class SoilPropertyPredictor:
    """Predict individual soil properties (pH, N, P, K)"""
    
    def __init__(self):
        self.models = {}
        self.targets = ['pH', 'N', 'P', 'K']
    
    def train_property_models(self, X: np.ndarray, y: np.ndarray, property_name: str):
        """Train model for a specific property"""
        from sklearn.ensemble import RandomForestRegressor
        
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X, y)
        self.models[property_name] = model
    
    def predict_property(self, X: np.ndarray, property_name: str) -> np.ndarray:
        """Predict a specific soil property"""
        if property_name not in self.models:
            raise ValueError(f"No model trained for {property_name}")
        
        return self.models[property_name].predict(X)


if __name__ == '__main__':
    # Example usage
    predictor = SoilPredictor()
    
    # Example input
    sample_features = {
        'N': 250,
        'P': 45,
        'K': 200,
        'pH': 6.5,
        'EC': 0.5,
        'OC': 1.2,
        'S': 20,
        'Zn': 2.0,
        'Fe': 10,
        'Cu': 1.5,
        'Mn': 8,
        'B': 1.0
    }
    
    print("Sample soil properties:")
    for k, v in sample_features.items():
        print(f"  {k}: {v}")