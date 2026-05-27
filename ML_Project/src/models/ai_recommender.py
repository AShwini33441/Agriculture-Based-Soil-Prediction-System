"""
AI-Powered Crop Recommendation Engine
Advanced crop recommendation using ML and rule-based reasoning
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')


class AICropRecommender:
    """AI-powered crop recommendation system"""
    
    def __init__(self):
        self.crop_model = None
        self.label_encoder = LabelEncoder()
        self.crop_database = self._init_crop_database()
        self._train_ml_model()
    
    def _init_crop_database(self) -> Dict:
        """Initialize comprehensive crop database"""
        return {
            'Rice': {
                'pH_range': (5.5, 7.0),
                'N_range': (200, 400),
                'P_range': (20, 60),
                'K_range': (150, 300),
                'rainfall': (1000, 2500),
                'temperature': (20, 35),
                'season': ['kharif', 'rabi'],
                'water_need': 'high',
                'suitability_score': 0.85
            },
            'Wheat': {
                'pH_range': (6.0, 7.5),
                'N_range': (150, 350),
                'P_range': (15, 50),
                'K_range': (120, 280),
                'rainfall': (500, 1500),
                'temperature': (10, 25),
                'season': ['rabi'],
                'water_need': 'medium',
                'suitability_score': 0.80
            },
            'Corn': {
                'pH_range': (5.8, 7.0),
                'N_range': (180, 400),
                'P_range': (25, 70),
                'K_range': (150, 350),
                'rainfall': (600, 2000),
                'temperature': (18, 32),
                'season': ['kharif', 'rabi'],
                'water_need': 'medium',
                'suitability_score': 0.82
            },
            'Cotton': {
                'pH_range': (5.5, 8.0),
                'N_range': (100, 300),
                'P_range': (20, 60),
                'K_range': (150, 350),
                'rainfall': (500, 1500),
                'temperature': (20, 35),
                'season': ['kharif'],
                'water_need': 'medium',
                'suitability_score': 0.78
            },
            'Soybean': {
                'pH_range': (6.0, 7.0),
                'N_range': (150, 350),
                'P_range': (20, 55),
                'K_range': (120, 300),
                'rainfall': (500, 1500),
                'temperature': (15, 30),
                'season': ['kharif'],
                'water_need': 'medium',
                'suitability_score': 0.75
            },
            'Sugarcane': {
                'pH_range': (6.0, 7.5),
                'N_range': (200, 450),
                'P_range': (25, 70),
                'K_range': (200, 400),
                'rainfall': (1000, 3000),
                'temperature': (20, 35),
                'season': ['annual'],
                'water_need': 'high',
                'suitability_score': 0.80
            },
            'Potato': {
                'pH_range': (5.0, 6.5),
                'N_range': (100, 250),
                'P_range': (15, 50),
                'K_range': (150, 300),
                'rainfall': (400, 1200),
                'temperature': (10, 25),
                'season': ['rabi', 'zaid'],
                'water_need': 'medium',
                'suitability_score': 0.72
            },
            'Tomato': {
                'pH_range': (6.0, 6.8),
                'N_range': (150, 300),
                'P_range': (25, 60),
                'K_range': (150, 350),
                'rainfall': (400, 1200),
                'temperature': (15, 30),
                'season': ['rabi', 'kharif'],
                'water_need': 'medium',
                'suitability_score': 0.70
            },
            'Millet': {
                'pH_range': (5.5, 7.5),
                'N_range': (80, 200),
                'P_range': (10, 30),
                'K_range': (80, 200),
                'rainfall': (300, 800),
                'temperature': (25, 35),
                'season': ['kharif'],
                'water_need': 'low',
                'suitability_score': 0.72
            },
            'Banana': {
                'pH_range': (5.0, 7.0),
                'N_range': (250, 500),
                'P_range': (150, 250),
                'K_range': (300, 600),
                'rainfall': (1200, 2500),
                'temperature': (26, 30),
                'season': ['annual'],
                'water_need': 'high',
                'suitability_score': 0.88
            },
            'Onion': {
                'pH_range': (6.0, 7.0),
                'N_range': (150, 300),
                'P_range': (40, 80),
                'K_range': (150, 250),
                'rainfall': (400, 1200),
                'temperature': (13, 24),
                'season': ['rabi'],
                'water_need': 'medium',
                'suitability_score': 0.68
            },
            'Garlic': {
                'pH_range': (6.0, 7.0),
                'N_range': (120, 220),
                'P_range': (40, 80),
                'K_range': (150, 250),
                'rainfall': (400, 900),
                'temperature': (12, 24),
                'season': ['rabi'],
                'water_need': 'low',
                'suitability_score': 0.66
            },
            'Brinjal': {
                'pH_range': (5.5, 6.8),
                'N_range': (150, 250),
                'P_range': (60, 90),
                'K_range': (150, 250),
                'rainfall': (500, 1200),
                'temperature': (20, 30),
                'season': ['kharif'],
                'water_need': 'medium',
                'suitability_score': 0.70
            },
            'Sunflower': {
                'pH_range': (6.0, 7.5),
                'N_range': (80, 150),
                'P_range': (30, 60),
                'K_range': (80, 120),
                'rainfall': (500, 1000),
                'temperature': (20, 30),
                'season': ['kharif'],
                'water_need': 'low',
                'suitability_score': 0.72
            },
            'Cabbage': {
                'pH_range': (6.0, 7.5),
                'N_range': (150, 300),
                'P_range': (30, 60),
                'K_range': (200, 400),
                'rainfall': (500, 1200),
                'temperature': (15, 25),
                'season': ['rabi'],
                'water_need': 'medium',
                'suitability_score': 0.75
            },
            'Carrot': {
                'pH_range': (6.0, 7.0),
                'N_range': (100, 200),
                'P_range': (30, 60),
                'K_range': (150, 300),
                'rainfall': (400, 1000),
                'temperature': (15, 25),
                'season': ['rabi'],
                'water_need': 'medium',
                'suitability_score': 0.70
            },
            'Cucumber': {
                'pH_range': (6.0, 7.0),
                'N_range': (150, 250),
                'P_range': (30, 60),
                'K_range': (150, 300),
                'rainfall': (500, 1200),
                'temperature': (20, 30),
                'season': ['kharif', 'zaid'],
                'water_need': 'medium',
                'suitability_score': 0.68
            },
            'Lettuce': {
                'pH_range': (6.0, 7.0),
                'N_range': (100, 200),
                'P_range': (20, 40),
                'K_range': (150, 250),
                'rainfall': (400, 800),
                'temperature': (10, 20),
                'season': ['rabi'],
                'water_need': 'medium',
                'suitability_score': 0.65
            },
            'Beans': {
                'pH_range': (6.0, 7.5),
                'N_range': (100, 200),
                'P_range': (20, 50),
                'K_range': (100, 200),
                'rainfall': (500, 1200),
                'temperature': (18, 28),
                'season': ['kharif'],
                'water_need': 'medium',
                'suitability_score': 0.72
            },
            'Peas': {
                'pH_range': (6.0, 7.5),
                'N_range': (100, 200),
                'P_range': (20, 50),
                'K_range': (100, 200),
                'rainfall': (400, 1000),
                'temperature': (10, 20),
                'season': ['rabi'],
                'water_need': 'medium',
                'suitability_score': 0.70
            },
            'Oat': {
                'pH_range': (5.5, 7.5),
                'N_range': (80, 150),
                'P_range': (15, 40),
                'K_range': (80, 150),
                'rainfall': (500, 1200),
                'temperature': (10, 20),
                'season': ['rabi'],
                'water_need': 'medium',
                'suitability_score': 0.68
            },
            'Sorghum': {
                'pH_range': (5.5, 7.5),
                'N_range': (100, 200),
                'P_range': (15, 40),
                'K_range': (100, 200),
                'rainfall': (400, 1000),
                'temperature': (25, 35),
                'season': ['kharif'],
                'water_need': 'low',
                'suitability_score': 0.74
            },
            'Spinach': {
                'pH_range': (6.0, 7.5),
                'N_range': (150, 250),
                'P_range': (30, 60),
                'K_range': (150, 250),
                'rainfall': (500, 1000),
                'temperature': (15, 25),
                'season': ['rabi'],
                'water_need': 'medium',
                'suitability_score': 0.67
            },
            'Pepper': {
                'pH_range': (6.0, 6.8),
                'N_range': (150, 250),
                'P_range': (40, 80),
                'K_range': (150, 300),
                'rainfall': (600, 1500),
                'temperature': (20, 30),
                'season': ['kharif'],
                'water_need': 'medium',
                'suitability_score': 0.69
            },
            'Lentils': {
                'pH_range': (6.0, 8.0),
                'N_range': (100, 200),
                'P_range': (20, 50),
                'K_range': (100, 200),
                'rainfall': (300, 800),
                'temperature': (15, 25),
                'season': ['rabi'],
                'water_need': 'low',
                'suitability_score': 0.71
            },
            'Rye': {
                'pH_range': (5.0, 7.5),
                'N_range': (80, 150),
                'P_range': (15, 40),
                'K_range': (80, 150),
                'rainfall': (500, 1200),
                'temperature': (8, 20),
                'season': ['rabi'],
                'water_need': 'medium',
                'suitability_score': 0.66
            },
            'Apple': {
                'pH_range': (6.0, 7.5),
                'N_range': (100, 200),
                'P_range': (50, 100),
                'K_range': (150, 300),
                'rainfall': (600, 1200),
                'temperature': (10, 25),
                'season': ['annual'],
                'water_need': 'medium',
                'suitability_score': 0.78
            },
            'Mango': {
                'pH_range': (5.5, 7.5),
                'N_range': (150, 300),
                'P_range': (50, 100),
                'K_range': (200, 400),
                'rainfall': (1000, 2500),
                'temperature': (20, 30),
                'season': ['annual'],
                'water_need': 'high',
                'suitability_score': 0.82
            },
            'Orange': {
                'pH_range': (6.0, 8.0),
                'N_range': (120, 250),
                'P_range': (40, 80),
                'K_range': (150, 300),
                'rainfall': (800, 1500),
                'temperature': (15, 28),
                'season': ['annual'],
                'water_need': 'medium',
                'suitability_score': 0.76
            },
            'Grapes': {
                'pH_range': (5.5, 7.5),
                'N_range': (100, 200),
                'P_range': (30, 60),
                'K_range': (200, 400),
                'rainfall': (600, 1200),
                'temperature': (15, 25),
                'season': ['annual'],
                'water_need': 'medium',
                'suitability_score': 0.77
            },
            'Papaya': {
                'pH_range': (5.5, 7.0),
                'N_range': (200, 400),
                'P_range': (60, 120),
                'K_range': (250, 500),
                'rainfall': (1000, 2000),
                'temperature': (22, 32),
                'season': ['annual'],
                'water_need': 'high',
                'suitability_score': 0.80
            },
            'Pineapple': {
                'pH_range': (5.5, 6.5),
                'N_range': (150, 300),
                'P_range': (40, 80),
                'K_range': (200, 400),
                'rainfall': (800, 1600),
                'temperature': (18, 28),
                'season': ['annual'],
                'water_need': 'high',
                'suitability_score': 0.75
            },
            'Guava': {
                'pH_range': (5.5, 8.0),
                'N_range': (100, 200),
                'P_range': (30, 60),
                'K_range': (100, 250),
                'rainfall': (600, 1200),
                'temperature': (18, 30),
                'season': ['annual'],
                'water_need': 'low',
                'suitability_score': 0.73
            },
            'Lemon': {
                'pH_range': (5.5, 8.5),
                'N_range': (130, 280),
                'P_range': (45, 90),
                'K_range': (160, 320),
                'rainfall': (800, 1500),
                'temperature': (15, 28),
                'season': ['annual'],
                'water_need': 'medium',
                'suitability_score': 0.74
            },
            'Strawberry': {
                'pH_range': (6.0, 7.0),
                'N_range': (120, 240),
                'P_range': (40, 80),
                'K_range': (180, 360),
                'rainfall': (600, 1200),
                'temperature': (12, 22),
                'season': ['rabi'],
                'water_need': 'medium',
                'suitability_score': 0.72
            },
            'Coconut': {
                'pH_range': (5.5, 7.5),
                'N_range': (180, 360),
                'P_range': (40, 80),
                'K_range': (240, 480),
                'rainfall': (1200, 2500),
                'temperature': (24, 32),
                'season': ['annual'],
                'water_need': 'high',
                'suitability_score': 0.81
            },
            'Pomegranate': {
                'pH_range': (5.5, 8.0),
                'N_range': (100, 200),
                'P_range': (35, 70),
                'K_range': (150, 300),
                'rainfall': (500, 1000),
                'temperature': (18, 28),
                'season': ['annual'],
                'water_need': 'low',
                'suitability_score': 0.74
            }
        }
    
    def _train_ml_model(self):
        """Train ML model for crop recommendation"""
        # Generate training data
        np.random.seed(42)
        n_samples = 1000
        
        features = []
        labels = []
        
        for _ in range(n_samples):
            # Random soil conditions
            pH = np.random.uniform(5.0, 8.0)
            N = np.random.uniform(100, 450)
            P = np.random.uniform(15, 70)
            K = np.random.uniform(100, 400)
            rainfall = np.random.uniform(400, 3000)
            temp = np.random.uniform(10, 35)
            
            # Find best matching crop
            best_crop = self._rule_based_recommend(pH, N, P, K, rainfall, temp)
            
            features.append([pH, N, P, K, rainfall, temp])
            labels.append(best_crop)
        
        # Train classifier
        self.crop_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.crop_model.fit(features, labels)
    
    def _rule_based_recommend(self, pH: float, N: float, P: float, 
                              K: float, rainfall: float, temp: float) -> str:
        """Rule-based crop recommendation"""
        scores = {}
        
        for crop, reqs in self.crop_database.items():
            score = 0
            count = 0
            
            # pH score
            ph_min, ph_max = reqs['pH_range']
            if ph_min <= pH <= ph_max:
                score += 1
            count += 1
            
            # N score
            n_min, n_max = reqs['N_range']
            if n_min <= N <= n_max:
                score += 1
            count += 1
            
            # P score
            p_min, p_max = reqs['P_range']
            if p_min <= P <= p_max:
                score += 1
            count += 1
            
            # K score
            k_min, k_max = reqs['K_range']
            if k_min <= K <= k_max:
                score += 1
            count += 1
            
            # Rainfall score
            r_min, r_max = reqs['rainfall']
            if r_min <= rainfall <= r_max:
                score += 1
            count += 1
            
            # Temperature score
            t_min, t_max = reqs['temperature']
            if t_min <= temp <= t_max:
                score += 1
            count += 1
            
            scores[crop] = score / count
        
        return max(scores, key=scores.get)
    
    def recommend(self, soil_data: Dict) -> Dict:
        """
        Recommend crops based on soil data
        
        Args:
            soil_data: Dictionary with keys 'pH', 'N', 'P', 'K', 'rainfall', 'temperature'
        
        Returns:
            Dictionary with recommendations and confidence scores
        """
        # Extract features
        pH = soil_data.get('pH', 6.5)
        N = soil_data.get('N', 250)
        P = soil_data.get('P', 40)
        K = soil_data.get('K', 200)
        rainfall = soil_data.get('rainfall', 1000)
        temperature = soil_data.get('temperature', 25)
        
        # ML-based prediction
        features = np.array([[pH, N, P, K, rainfall, temperature]])
        ml_prediction = self.crop_model.predict(features)[0]
        
        # Rule-based scoring
        rule_scores = self._calculate_suitability(pH, N, P, K, rainfall, temperature)
        
        # Combine results
        recommendations = []
        for crop, score in sorted(rule_scores.items(), key=lambda x: x[1], reverse=True):
            recommendations.append({
                'crop': crop,
                'suitability': round(score * 100, 1),
                'reason': self._get_recommendation_reason(crop, pH, N, P, K)
            })
        
        return {
            'primary_recommendation': recommendations[0]['crop'] if recommendations else None,
            'alternatives': recommendations[1:4],
            'soil_analysis': {
                'pH': round(pH, 2),
                'nitrogen': round(N, 1),
                'phosphorus': round(P, 1),
                'potassium': round(K, 1),
                'rainfall': round(rainfall, 0),
                'temperature': round(temperature, 1)
            },
            'ml_consensus': ml_prediction,
            'confidence': round(recommendations[0]['suitability'] if recommendations else 0, 1)
        }
    
    def _calculate_suitability(self, pH: float, N: float, P: float, 
                                K: float, rainfall: float, temp: float) -> Dict:
        """Calculate crop suitability scores"""
        scores = {}
        
        for crop, reqs in self.crop_database.items():
            score = 0
            
            # pH score (weighted 20%)
            ph_min, ph_max = reqs['pH_range']
            ph_center = (ph_min + ph_max) / 2
            ph_score = 1 - min(abs(pH - ph_center) / (ph_max - ph_min), 1)
            score += ph_score * 0.20
            
            # N score (weighted 15%)
            n_min, n_max = reqs['N_range']
            n_center = (n_min + n_max) / 2
            n_score = 1 - min(abs(N - n_center) / (n_max - n_min), 1)
            score += n_score * 0.15
            
            # P score (weighted 15%)
            p_min, p_max = reqs['P_range']
            p_center = (p_min + p_max) / 2
            p_score = 1 - min(abs(P - p_center) / (p_max - p_min), 1)
            score += p_score * 0.15
            
            # K score (weighted 15%)
            k_min, k_max = reqs['K_range']
            k_center = (k_min + k_max) / 2
            k_score = 1 - min(abs(K - k_center) / (k_max - k_min), 1)
            score += k_score * 0.15
            
            # Rainfall score (weighted 20%)
            r_min, r_max = reqs['rainfall']
            r_center = (r_min + r_max) / 2
            r_score = 1 - min(abs(rainfall - r_center) / (r_max - r_min), 1)
            score += r_score * 0.20
            
            # Temperature score (weighted 15%)
            t_min, t_max = reqs['temperature']
            t_center = (t_min + t_max) / 2
            t_score = 1 - min(abs(temp - t_center) / (t_max - t_min), 1)
            score += t_score * 0.15
            
            scores[crop] = score
        
        return scores
    
    def _get_recommendation_reason(self, crop: str, pH: float, N: float, 
                                    P: float, K: float) -> str:
        """Generate recommendation reason"""
        reqs = self.crop_database.get(crop, {})
        
        reasons = []
        
        # pH check
        ph_min, ph_max = reqs.get('pH_range', (6.0, 7.0))
        if ph_min <= pH <= ph_max:
            reasons.append(f"optimal pH range ({pH:.1f})")
        else:
            reasons.append(f"pH {pH:.1f} outside ideal range")
        
        # Nutrient check
        n_min, n_max = reqs.get('N_range', (200, 400))
        if n_min <= N <= n_max:
            reasons.append("adequate nitrogen")
        
        return ", ".join(reasons[:2])
    
    def get_seasonal_recommendations(self, month: int) -> List[str]:
        """Get crops suitable for current season"""
        season_map = {
            (4, 5, 6, 7, 8, 9): 'kharif',
            (10, 11, 12, 1, 2, 3): 'rabi',
            (3, 4, 5): 'zaid'
        }
        
        current_season = 'kharif'
        for months, season in season_map.items():
            if month in months:
                current_season = season
                break
        
        seasonal_crops = []
        for crop, reqs in self.crop_database.items():
            if current_season in reqs.get('season', []):
                seasonal_crops.append(crop)
        
        return seasonal_crops