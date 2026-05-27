"""
ML Model Trainer Module
Trains and evaluates multiple ML models for soil prediction
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestRegressor, 
    GradientBoostingRegressor,
    AdaBoostRegressor
)
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
from pathlib import Path
from typing import Dict, Any, Optional
import warnings
warnings.filterwarnings('ignore')

# Try to import optional dependencies
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available, skipping...")

try:
    from lightgbm import LGBMRegressor
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("LightGBM not available, skipping...")


class ModelTrainer:
    """Train and evaluate multiple ML models for soil prediction"""
    
    def __init__(self, models_dir: str = 'models'):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.models = {}
        self.results = {}
        
    def get_models(self) -> Dict[str, Any]:
        """Get dictionary of models to train"""
        models = {
            'Random Forest': RandomForestRegressor(
                n_estimators=100, 
                max_depth=10,
                random_state=42
            ),
            'Gradient Boosting': GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            ),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=0.1),
            'SVR': SVR(kernel='rbf', C=100, gamma='scale'),
            'MLP Neural Network': MLPRegressor(
                hidden_layer_sizes=(100, 50),
                max_iter=500,
                random_state=42,
                early_stopping=True
            ),
        }
        
        # Add XGBoost if available
        if XGBOOST_AVAILABLE:
            models['XGBoost'] = XGBRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42,
                verbosity=0
            )
        
        # Add LightGBM if available
        if LIGHTGBM_AVAILABLE:
            models['LightGBM'] = LGBMRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42,
                verbose=-1
            )
        
        return models
    
    def train_all_models(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict:
        """Train all models"""
        models = self.get_models()
        trained_models = {}
        
        print("Training models...")
        for name, model in models.items():
            print(f"  Training {name}...")
            model.fit(X_train, y_train)
            trained_models[name] = model
            self.models[name] = model
        
        return trained_models
    
    def evaluate_all_models(self, X_test: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
        """Evaluate all trained models"""
        results = []
        
        print("\nEvaluating models...")
        for name, model in self.models.items():
            y_pred = model.predict(X_test)
            
            metrics = {
                'Model': name,
                'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
                'MAE': mean_absolute_error(y_test, y_pred),
                'R2 Score': r2_score(y_test, y_pred)
            }
            results.append(metrics)
            self.results[name] = metrics
            
            print(f"  {name}: R2={metrics['R2 Score']:.4f}, RMSE={metrics['RMSE']:.4f}")
        
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('R2 Score', ascending=False)
        
        return results_df
    
    def get_best_model(self) -> tuple:
        """Get the best performing model"""
        if not self.results:
            raise ValueError("No model results available. Train models first.")
        
        best_name = max(self.results, key=lambda x: self.results[x]['R2 Score'])
        return best_name, self.models[best_name], self.results[best_name]
    
    def save_model(self, model_name: str, filepath: Optional[str] = None):
        """Save a trained model to disk"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        if filepath is None:
            filepath = self.models_dir / f"{model_name.lower().replace(' ', '_')}_model.pkl"
        
        joblib.dump(self.models[model_name], filepath)
        print(f"Saved {model_name} to {filepath}")
    
    def save_all_models(self):
        """Save all trained models"""
        for model_name in self.models:
            self.save_model(model_name)
    
    def load_model(self, model_name: str, filepath: str):
        """Load a model from disk"""
        model = joblib.load(filepath)
        self.models[model_name] = model
        print(f"Loaded {model_name} from {filepath}")
        return model
    
    def get_feature_importance(self, feature_names: list) -> pd.DataFrame:
        """Get feature importance from tree-based models"""
        importance_dict = {}
        
        for name, model in self.models.items():
            if hasattr(model, 'feature_importances_'):
                importance_dict[name] = model.feature_importances_
        
        if not importance_dict:
            return pd.DataFrame()
        
        # Average importance across models
        avg_importance = np.mean(list(importance_dict.values()), axis=0)
        
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': avg_importance
        }).sort_values('Importance', ascending=False)
        
        return importance_df


if __name__ == '__main__':
    # Example usage
    from src.data.loader import SoilDataLoader
    from src.data.preprocessor import SoilPreprocessor
    
    # Load and preprocess data
    loader = SoilDataLoader()
    df = loader.generate_synthetic_data(1000)
    
    preprocessor = SoilPreprocessor()
    processed = preprocessor.process(df)
    
    # Split data
    X_train, X_test, y_train, y_test = preprocessor.split_data(
        processed['X'], processed['y']
    )
    
    # Train models
    trainer = ModelTrainer()
    trainer.train_all_models(X_train, y_train)
    
    # Evaluate
    results = trainer.evaluate_all_models(X_test, y_test)
    print("\nModel Comparison:")
    print(results)
    
    # Get best model
    best_name, best_model, best_metrics = trainer.get_best_model()
    print(f"\nBest Model: {best_name}")
    print(f"R2 Score: {best_metrics['R2 Score']:.4f}")