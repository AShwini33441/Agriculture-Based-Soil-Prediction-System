"""
Anomaly Detection Module
Detects unusual soil patterns and generates alerts
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import EllipticEnvelope
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class SoilAnomalyDetector:
    """Detect anomalies in soil data for alerts and warnings"""
    
    def __init__(self, contamination: float = 0.05):
        self.contamination = contamination
        self.scalers = {}
        self.models = {}
        self.baseline_stats = {}
        
    def fit(self, X: np.ndarray, feature_names: Optional[List[str]] = None):
        """
        Fit anomaly detection models on normal soil data
        
        Args:
            X: Training data (n_samples, n_features)
            feature_names: Optional list of feature names
        """
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        self.scalers['default'] = scaler
        
        # Calculate baseline statistics
        self.baseline_stats = self._calculate_baseline(X, feature_names)
        
        # Train multiple anomaly detection models
        self.models = {
            'isolation_forest': IsolationForest(
                contamination=self.contamination,
                random_state=42,
                n_estimators=100
            ),
            'lof': LocalOutlierFactor(
                contamination=self.contamination,
                novelty=True
            ),
            'robust_covariance': EllipticEnvelope(
                contamination=self.contamination,
                random_state=42
            )
        }
        
        # Fit each model
        for name, model in self.models.items():
            try:
                model.fit(X_scaled)
            except Exception as e:
                print(f"Warning: {name} failed to fit: {e}")
                del self.models[name]
        
        return self
    
    def _calculate_baseline(self, X: np.ndarray, feature_names: Optional[List[str]]) -> Dict:
        """Calculate baseline statistics for each feature"""
        stats = {}
        
        feature_names = feature_names or [f'feature_{i}' for i in range(X.shape[1])]
        
        for i, name in enumerate(feature_names):
            stats[name] = {
                'mean': float(np.mean(X[:, i])),
                'std': float(np.std(X[:, i])),
                'min': float(np.min(X[:, i])),
                'max': float(np.max(X[:, i])),
                'q25': float(np.percentile(X[:, i], 25)),
                'q75': float(np.percentile(X[:, i], 75)),
                'median': float(np.median(X[:, i]))
            }
        
        return stats
    
    def detect(self, X: np.ndarray) -> Dict:
        """
        Detect anomalies in soil data
        
        Args:
            X: Data to check (n_samples, n_features) or (n_features,)
        
        Returns:
            Dictionary with anomaly results
        """
        # Handle single sample
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        # Scale data
        X_scaled = self.scalers['default'].transform(X)
        
        results = {
            'is_anomaly': [],
            'anomaly_score': [],
            'severity': [],
            'alerts': []
        }
        
        # Ensemble anomaly detection
        anomaly_votes = np.zeros(len(X))
        
        for name, model in self.models.items():
            try:
                if name == 'lof':
                    predictions = model.predict(X_scaled)
                else:
                    predictions = model.predict(X_scaled)
                
                # Convert to binary (1 = anomaly, 0 = normal)
                binary = (predictions == -1).astype(int)
                anomaly_votes += binary
                
                # Get scores
                if hasattr(model, 'score_samples'):
                    scores = model.score_samples(X_scaled)
                    results['anomaly_score'].extend([-s for s in scores])
                else:
                    results['anomaly_score'].extend([0] * len(X))
                    
            except Exception as e:
                print(f"Warning: {name} detection failed: {e}")
        
        # Majority voting
        threshold = len(self.models) / 2
        results['is_anomaly'] = (anomaly_votes > threshold).tolist()
        
        # Calculate severity (0-100)
        max_votes = len(self.models)
        severity_scores = (anomaly_votes / max_votes) * 100
        results['severity'] = severity_scores.tolist()
        
        # Generate alerts for each sample
        for i in range(len(X)):
            if results['is_anomaly'][i]:
                alerts = self._generate_alerts(X[i], results['severity'][i])
                results['alerts'].append(alerts)
            else:
                results['alerts'].append([])
        
        return results
    
    def _generate_alerts(self, sample: np.ndarray, severity: float) -> List[Dict]:
        """Generate specific alerts for anomalous sample"""
        alerts = []
        
        feature_names = list(self.baseline_stats.keys())
        
        for i, (name, value) in enumerate(zip(feature_names, sample)):
            if i >= len(self.baseline_stats):
                continue
                
            stats = self.baseline_stats[name]
            
            # Check if value is outside normal range
            lower_bound = stats['q25'] - 1.5 * (stats['q75'] - stats['q25'])
            upper_bound = stats['q75'] + 1.5 * (stats['q75'] - stats['q25'])
            
            if value < lower_bound:
                alerts.append({
                    'type': 'low_value',
                    'feature': name,
                    'value': float(value),
                    'expected_range': (float(lower_bound), float(upper_bound)),
                    'severity': 'high' if severity > 70 else 'medium',
                    'message': f"{name} is unusually low: {value:.2f} (expected: {lower_bound:.2f}-{upper_bound:.2f})",
                    'recommendation': self._get_recommendation(name, 'low')
                })
            elif value > upper_bound:
                alerts.append({
                    'type': 'high_value',
                    'feature': name,
                    'value': float(value),
                    'expected_range': (float(lower_bound), float(upper_bound)),
                    'severity': 'high' if severity > 70 else 'medium',
                    'message': f"{name} is unusually high: {value:.2f} (expected: {lower_bound:.2f}-{upper_bound:.2f})",
                    'recommendation': self._get_recommendation(name, 'high')
                })
        
        return alerts
    
    def _get_recommendation(self, feature: str, direction: str) -> str:
        """Get recommendation for anomalous feature"""
        recommendations = {
            'pH': {
                'low': 'Consider adding lime to raise soil pH',
                'high': 'Consider adding sulfur or organic matter to lower soil pH'
            },
            'nitrogen': {
                'low': 'Apply nitrogen fertilizer or plant nitrogen-fixing crops',
                'high': 'Reduce nitrogen application and test for nutrient leaching'
            },
            'phosphorus': {
                'low': 'Apply phosphorus fertilizer or use rock phosphate',
                'high': 'Reduce phosphorus application to prevent runoff'
            },
            'potassium': {
                'low': 'Apply potassium fertilizer or use potash',
                'high': 'Reduce potassium application and check for salt buildup'
            },
            'moisture': {
                'low': 'Increase irrigation or apply mulch to retain moisture',
                'high': 'Improve drainage or reduce irrigation'
            }
        }
        
        # Try to match feature name
        for key in recommendations:
            if key.lower() in feature.lower():
                return recommendations[key][direction]
        
        return f"Investigate {feature} levels and adjust management practices"
    
    def check_soil_health(self, soil_data: Dict) -> Dict:
        """
        Check overall soil health and generate report
        
        Args:
            soil_data: Dictionary with soil feature values
        
        Returns:
            Health report dictionary
        """
        # Convert to array
        feature_names = list(soil_data.keys())
        X = np.array([[soil_data.get(f, 0) for f in feature_names]])
        
        # Detect anomalies
        results = self.detect(X)
        
        # Generate health score
        health_score = 100
        if results['is_anomaly'][0]:
            health_score = 100 - results['severity'][0]
        
        # Categorize health
        if health_score >= 90:
            health_status = 'excellent'
        elif health_score >= 70:
            health_status = 'good'
        elif health_score >= 50:
            health_status = 'fair'
        else:
            health_status = 'poor'
        
        return {
            'health_score': round(health_score, 1),
            'status': health_status,
            'is_anomaly': results['is_anomaly'][0],
            'severity': results['severity'][0],
            'alerts': results['alerts'][0] if results['alerts'] else [],
            'feature_analysis': self._analyze_features(soil_data)
        }
    
    def _analyze_features(self, soil_data: Dict) -> Dict:
        """Analyze individual features"""
        analysis = {}
        
        for feature, value in soil_data.items():
            if feature in self.baseline_stats:
                stats = self.baseline_stats[feature]
                z_score = (value - stats['mean']) / stats['std'] if stats['std'] > 0 else 0
                
                analysis[feature] = {
                    'value': value,
                    'z_score': round(z_score, 2),
                    'status': 'normal' if abs(z_score) < 2 else 'abnormal',
                    'percentile': self._calculate_percentile(value, feature)
                }
        
        return analysis
    
    def _calculate_percentile(self, value: float, feature: str) -> int:
        """Calculate percentile rank"""
        if feature not in self.baseline_stats:
            return 50
        
        stats = self.baseline_stats[feature]
        
        # Simple percentile calculation
        if value <= stats['min']:
            return 0
        elif value >= stats['max']:
            return 100
        else:
            percentile = (value - stats['min']) / (stats['max'] - stats['min']) * 100
            return int(percentile)