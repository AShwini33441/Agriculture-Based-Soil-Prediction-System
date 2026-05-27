"""
Crop Disease Warning System
Monitors conditions and provides disease risk alerts for crops and soil
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


class DiseaseDatabase:
    """Database of crop diseases and their conditions"""
    
    def __init__(self):
        self.diseases = self._init_disease_database()
    
    def _init_disease_database(self) -> Dict:
        """Initialize disease database with conditions"""
        return {
            # Fungal Diseases
            'Powdery Mildew': {
                'category': 'fungal',
                'crops': ['wheat', 'barley', 'corn', 'cotton', 'grapes', 'tomato'],
                'conditions': {
                    'temp_min': 20, 'temp_max': 30,
                    'humidity_min': 50, 'humidity_max': 90,
                    'rainfall_max': 10
                },
                'symptoms': 'White powdery spots on leaves',
                'severity': 'high',
                'prevention': 'Use resistant varieties / Improve air circulation',
                'treatment': 'Apply sulfur-based fungicides'
            },
            'Rust Disease': {
                'category': 'fungal',
                'crops': ['wheat', 'corn', 'soybean', 'coffee'],
                'conditions': {
                    'temp_min': 15, 'temp_max': 25,
                    'humidity_min': 80, 'humidity_max': 100,
                    'rainfall_min': 5
                },
                'symptoms': 'Orange/brown pustules on leaves',
                'severity': 'critical',
                'prevention': 'Plant early maturing varieties / Remove infected debris',
                'treatment': 'Apply triazole fungicides'
            },
            'Blight': {
                'category': 'fungal',
                'crops': ['tomato', 'potato', 'pepper'],
                'conditions': {
                    'temp_min': 18, 'temp_max': 28,
                    'humidity_min': 85, 'humidity_max': 100,
                    'rainfall_min': 10
                },
                'symptoms': 'Dark water-soaked lesions on leaves',
                'severity': 'critical',
                'prevention': 'Use disease-free seeds / Crop rotation',
                'treatment': 'Apply copper-based fungicides'
            },
            'Root Rot': {
                'category': 'fungal',
                'crops': ['rice', 'wheat', 'cotton', 'tomato', 'potato'],
                'conditions': {
                    'temp_min': 20, 'temp_max': 35,
                    'humidity_min': 70, 'humidity_max': 100,
                    'rainfall_min': 50
                },
                'symptoms': 'Brown, mushy roots with foul odor',
                'severity': 'high',
                'prevention': 'Improve drainage / Avoid overwatering',
                'treatment': 'Apply metalaxyl fungicides'
            },
            'Downy Mildew': {
                'category': 'fungal',
                'crops': ['grapes', 'cucumber', 'melon', 'lettuce'],
                'conditions': {
                    'temp_min': 15, 'temp_max': 25,
                    'humidity_min': 90, 'humidity_max': 100,
                    'rainfall_min': 5
                },
                'symptoms': 'Yellowish spots with white mold on undersides',
                'severity': 'high',
                'prevention': 'Plant resistant varieties / Ensure good airflow',
                'treatment': 'Apply phosphonate fungicides'
            },
            
            # Bacterial Diseases
            'Bacterial Blight': {
                'category': 'bacterial',
                'crops': ['rice', 'wheat', 'cotton', 'tomato'],
                'conditions': {
                    'temp_min': 25, 'temp_max': 35,
                    'humidity_min': 80, 'humidity_max': 100,
                    'rainfall_min': 10
                },
                'symptoms': 'Water-soaked lesions turning brown',
                'severity': 'high',
                'prevention': 'Use certified seeds / Avoid working in wet fields',
                'treatment': 'Apply streptomycin or copper'
            },
            'Bacterial Wilt': {
                'category': 'bacterial',
                'crops': ['tomato', 'potato', 'pepper', 'eggplant'],
                'conditions': {
                    'temp_min': 25, 'temp_max': 35,
                    'humidity_min': 60, 'humidity_max': 80,
                    'rainfall_max': 20
                },
                'symptoms': 'Wilting despite moist soil, brown vascular tissue',
                'severity': 'critical',
                'prevention': 'Use resistant varieties / Control nematodes',
                'treatment': 'No effective treatment - remove infected plants'
            },
            
            # Viral Diseases
            'Mosaic Virus': {
                'category': 'viral',
                'crops': ['tomato', 'pepper', 'cucumber', 'wheat', 'corn'],
                'conditions': {
                    'temp_min': 20, 'temp_max': 30,
                    'humidity_min': 40, 'humidity_max': 70,
                    'rainfall_max': 15
                },
                'symptoms': 'Mottled light and dark green patterns on leaves',
                'severity': 'moderate',
                'prevention': 'Use virus-free seeds / Control insect vectors',
                'treatment': 'No cure - remove infected plants'
            },
            'Leaf Curl': {
                'category': 'viral',
                'crops': ['tomato', 'pepper'],
                'conditions': {
                    'temp_min': 25, 'temp_max': 35,
                    'humidity_min': 30, 'humidity_max': 60,
                    'rainfall_max': 10
                },
                'symptoms': 'Curled and distorted leaves',
                'severity': 'high',
                'prevention': 'Control whiteflies / Use resistant varieties',
                'treatment': 'No cure - remove infected plants'
            },
            
            # Soil-borne Diseases
            'Soil Fusarium Wilt': {
                'category': 'soil-borne',
                'crops': ['tomato', 'potato', 'cotton', 'banana'],
                'conditions': {
                    'temp_min': 25, 'temp_max': 35,
                    'humidity_min': 50, 'humidity_max': 80,
                    'rainfall_max': 30
                },
                'symptoms': 'Yellowing starting from lower leaves, wilting',
                'severity': 'critical',
                'prevention': 'Soil solarization / Use resistant rootstocks',
                'treatment': 'No effective treatment'
            },
            'Nematode Infestation': {
                'category': 'pest',
                'crops': ['tomato', 'potato', 'carrot', 'lettuce', 'banana'],
                'conditions': {
                    'temp_min': 20, 'temp_max': 35,
                    'humidity_min': 40, 'humidity_max': 80,
                    'rainfall_min': 20
                },
                'symptoms': 'Stunted growth, yellowing, root galls',
                'severity': 'high',
                'prevention': 'Crop rotation / Soil fumigation',
                'treatment': 'Apply nematicides'
            }
        }


class CropDiseaseWarningSystem:
    """System for predicting and warning about crop diseases"""
    
    def __init__(self):
        self.db = DiseaseDatabase()
        self.alert_history = []
    
    def assess_disease_risk(self, weather_data: Dict, crop_type: str = 'general') -> Dict:
        """
        Assess disease risk based on weather conditions
        
        Args:
            weather_data: Dictionary with weather parameters
            crop_type: Type of crop (or 'general' for all)
        
        Returns:
            Dictionary with disease risk assessment
        """
        temperature = weather_data.get('temperature', 25)
        humidity = weather_data.get('humidity', 70)
        rainfall = weather_data.get('rainfall', 0)
        
        disease_risks = []
        critical_alerts = []
        warnings_list = []
        
        for disease_name, disease_info in self.db.diseases.items():
            # Check if crop is affected
            crop_list = [c.lower() for c in disease_info['crops']]
            if crop_type != 'general' and crop_type.lower() not in crop_list:
                continue
            
            # Calculate risk score
            risk_score = self._calculate_risk_score(
                disease_info['conditions'],
                temperature,
                humidity,
                rainfall
            )
            
            if risk_score > 0.5:
                disease_risks.append({
                    'disease': disease_name,
                    'category': disease_info['category'],
                    'risk_level': risk_score,
                    'severity': disease_info['severity'],
                    'symptoms': disease_info['symptoms'],
                    'prevention': disease_info['prevention'],
                    'treatment': disease_info['treatment']
                })
                
                if disease_info['severity'] == 'critical' and risk_score > 0.7:
                    critical_alerts.append(disease_name)
                elif risk_score > 0.6:
                    warnings_list.append(disease_name)
        
        # Sort by risk level
        disease_risks.sort(key=lambda x: x['risk_level'], reverse=True)
        
        # Calculate overall risk
        overall_risk = self._calculate_overall_risk(disease_risks)
        
        return {
            'overall_risk': overall_risk,
            'disease_risks': disease_risks[:10],
            'critical_alerts': critical_alerts,
            'warnings': warnings_list,
            'recommendations': self._get_recommendations(disease_risks, overall_risk),
            'weather_conditions': {
                'temperature': temperature,
                'humidity': humidity,
                'rainfall': rainfall
            }
        }
    
    def _calculate_risk_score(self, conditions: Dict, temp: float, humidity: float, rainfall: float) -> float:
        """Calculate disease risk score (0-1) based on conditions"""
        score = 0
        factors = 0
        
        # Temperature factor
        if 'temp_min' in conditions and 'temp_max' in conditions:
            if conditions['temp_min'] <= temp <= conditions['temp_max']:
                score += 1
            factors += 1
        
        # Humidity factor
        if 'humidity_min' in conditions and 'humidity_max' in conditions:
            if conditions['humidity_min'] <= humidity <= conditions['humidity_max']:
                score += 1
            elif humidity > conditions['humidity_max']:
                score += 0.5
            factors += 1
        
        # Rainfall factors
        if 'rainfall_min' in conditions:
            if rainfall >= conditions['rainfall_min']:
                score += 1
            factors += 1
        
        if 'rainfall_max' in conditions:
            if rainfall <= conditions['rainfall_max']:
                score += 1
            factors += 1
        
        return score / factors if factors > 0 else 0
    
    def _calculate_overall_risk(self, disease_risks: List) -> str:
        """Calculate overall disease risk level"""
        if not disease_risks:
            return 'low'
        
        if any(d['severity'] == 'critical' for d in disease_risks):
            if any(d['risk_level'] > 0.7 for d in disease_risks if d['severity'] == 'critical'):
                return 'critical'
            return 'high'
        
        high_risk_count = sum(1 for d in disease_risks if d['risk_level'] > 0.6)
        if high_risk_count >= 3:
            return 'high'
        elif high_risk_count >= 1:
            return 'moderate'
        
        return 'low'
    
    def _get_recommendations(self, disease_risks: List, overall_risk: str) -> List[str]:
        """Get preventive recommendations"""
        recommendations = []
        
        if overall_risk in ['critical', 'high']:
            recommendations.append("Apply preventive fungicide within 24 hours")
            recommendations.append("Increase monitoring frequency to daily")
        
        categories = set(d['category'] for d in disease_risks)
        
        if 'fungal' in categories:
            recommendations.append("Improve air circulation around plants")
            recommendations.append("Remove infected plant material immediately")
        
        if 'bacterial' in categories:
            recommendations.append("Avoid working with plants when wet")
            recommendations.append("Disinfect tools between plants")
        
        if 'viral' in categories:
            recommendations.append("Control insect vectors (aphids, whiteflies)")
            recommendations.append("Remove and destroy infected plants")
        
        if 'soil-borne' in categories:
            recommendations.append("Consider soil solarization")
            recommendations.append("Practice long crop rotation (3+ years)")
        
        return recommendations[:5]
    
    def get_soil_health_diseases(self, soil_data: Dict) -> Dict:
        """Assess soil-borne disease risks"""
        risks = []
        
        moisture = soil_data.get('moisture', soil_data.get('rainfall', 0))
        if moisture > 50:
            risks.append({
                'disease': 'Root Rot',
                'risk': 'high',
                'cause': 'Excessive soil moisture',
                'action': 'Improve drainage / Reduce irrigation'
            })
        
        ph = soil_data.get('pH', 6.5)
        if ph < 5.0:
            risks.append({
                'disease': 'Soil Acidity Diseases',
                'risk': 'moderate',
                'cause': 'Low soil pH',
                'action': 'Apply lime to adjust pH'
            })
        elif ph > 8.0:
            risks.append({
                'disease': 'Alkalinity Stress',
                'risk': 'moderate',
                'cause': 'High soil pH',
                'action': 'Apply sulfur or organic matter'
            })
        
        temp = soil_data.get('temperature', soil_data.get('temperature', 25))
        if temp > 30:
            risks.append({
                'disease': 'Soil-borne Fungal Growth',
                'risk': 'high',
                'cause': 'High soil temperature',
                'action': 'Apply mulch to cool soil / Increase irrigation'
            })
        
        return {
            'soil_disease_risks': risks,
            'overall_soil_health': 'good' if not risks else 'at_risk'
        }


class DiseaseAlertSimulator:
    """Simulate disease alert scenarios for testing"""
    
    def __init__(self, seed: int = 42):
        self.seed = seed
        np.random.seed(seed)
    
    def generate_weather_scenario(self, scenario_type: str = 'normal') -> Dict:
        """Generate weather scenarios for disease testing"""
        scenarios = {
            'normal': {'temperature': 25, 'humidity': 60, 'rainfall': 5},
            'humid': {'temperature': 25, 'humidity': 95, 'rainfall': 15},
            'hot_humid': {'temperature': 32, 'humidity': 85, 'rainfall': 20},
            'dry': {'temperature': 35, 'humidity': 30, 'rainfall': 0},
            'cold_wet': {'temperature': 15, 'humidity': 95, 'rainfall': 30}
        }
        
        return scenarios.get(scenario_type, scenarios['normal'])
    
    def get_disease_forecast(self, days: int = 7) -> List[Dict]:
        """Generate disease risk forecast"""
        from src.utils.weather_alerts import WeatherSimulator
        
        weather_sim = WeatherSimulator(seed=self.seed)
        disease_system = CropDiseaseWarningSystem()
        
        forecast = []
        weather_forecast = weather_sim.generate_forecast(days=days)
        
        for day in weather_forecast:
            assessment = disease_system.assess_disease_risk(day)
            forecast.append({
                'date': day.get('date', ''),
                'weather': day,
                'disease_risk': assessment['overall_risk'],
                'top_diseases': [d['disease'] for d in assessment['disease_risks'][:3]]
            })
        
        return forecast