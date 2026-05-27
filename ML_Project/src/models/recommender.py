"""
Crop Recommendation Module
Recommends suitable crops based on soil properties
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional


class CropRecommender:
    """Recommend crops based on soil properties"""
    
    def __init__(self):
        # Crop requirements database
        self.crop_requirements = {
            'Rice': {
                'pH_min': 5.5, 'pH_max': 7.0,
                'N_min': 200, 'N_max': 400,
                'P_min': 20, 'P_max': 60,
                'K_min': 150, 'K_max': 300,
                'description': 'Grows well in flooded conditions with pH 5.5-7.0'
            },
            'Wheat': {
                'pH_min': 6.0, 'pH_max': 7.5,
                'N_min': 150, 'N_max': 350,
                'P_min': 15, 'P_max': 50,
                'K_min': 120, 'K_max': 280,
                'description': 'Prefers well-drained loamy soils with pH 6.0-7.5'
            },
            'Corn': {
                'pH_min': 5.8, 'pH_max': 7.0,
                'N_min': 180, 'N_max': 400,
                'P_min': 25, 'P_max': 70,
                'K_min': 150, 'K_max': 350,
                'description': 'Requires high nutrients and pH 5.8-7.0'
            },
            'Cotton': {
                'pH_min': 5.5, 'pH_max': 8.0,
                'N_min': 100, 'N_max': 300,
                'P_min': 20, 'P_max': 60,
                'K_min': 150, 'K_max': 350,
                'description': 'Tolerates wide pH range (5.5-8.0), needs good drainage'
            },
            'Soybean': {
                'pH_min': 6.0, 'pH_max': 7.0,
                'N_min': 150, 'N_max': 350,
                'P_min': 20, 'P_max': 55,
                'K_min': 120, 'K_max': 300,
                'description': 'Prefers pH 6.0-7.0, moderate nutrient requirements'
            },
            'Potato': {
                'pH_min': 5.0, 'pH_max': 6.5,
                'N_min': 150, 'N_max': 300,
                'P_min': 30, 'P_max': 60,
                'K_min': 200, 'K_max': 400,
                'description': 'Prefers acidic soils (pH 5.0-6.5), high potassium',
                'seasons': ['winter', 'spring'],
                'temperature_range': '15-20°C'
            },
            'Tomato': {
                'pH_min': 6.0, 'pH_max': 6.8,
                'N_min': 200, 'N_max': 400,
                'P_min': 30, 'P_max': 70,
                'K_min': 200, 'K_max': 400,
                'description': 'Requires pH 6.0-6.8, high potassium for fruit development',
                'seasons': ['summer', 'spring'],
                'temperature_range': '20-30°C'
            },
            'Sugarcane': {
                'pH_min': 6.0, 'pH_max': 7.5,
                'N_min': 150, 'N_max': 400,
                'P_min': 15, 'P_max': 50,
                'K_min': 150, 'K_max': 350,
                'description': 'Tolerates pH 6.0-7.5, needs moderate nutrients'
            },
            'Groundnut': {
                'pH_min': 5.5, 'pH_max': 7.0,
                'N_min': 150, 'N_max': 300,
                'P_min': 20, 'P_max': 55,
                'K_min': 150, 'K_max': 300,
                'description': 'Prefers pH 5.5-7.0, sandy loam soils'
            },
            'Mustard': {
                'pH_min': 6.0, 'pH_max': 7.5,
                'N_min': 100, 'N_max': 250,
                'P_min': 15, 'P_max': 45,
                'K_min': 100, 'K_max': 250,
                'description': 'Prefers pH 6.0-7.5, moderate nutrient needs'
            },
            'Barley': {
                'pH_min': 6.0, 'pH_max': 7.5,
                'N_min': 100, 'N_max': 250,
                'P_min': 15, 'P_max': 45,
                'K_min': 100, 'K_max': 250,
                'description': 'Tolerates slightly alkaline soils (pH up to 7.5)'
            },
            'Chickpea': {
                'pH_min': 6.0, 'pH_max': 8.0,
                'N_min': 100, 'N_max': 250,
                'P_min': 20, 'P_max': 50,
                'K_min': 150, 'K_max': 300,
                'description': 'Tolerates pH 6.0-8.0, drought tolerant'
            },
            'Millet': {
                'pH_min': 5.5, 'pH_max': 7.5,
                'N_min': 80, 'N_max': 200,
                'P_min': 10, 'P_max': 30,
                'K_min': 80, 'K_max': 200,
                'description': 'Drought resistant and suitable for low-fertility soils'
            },
            'Banana': {
                'pH_min': 5.0, 'pH_max': 7.0,
                'N_min': 250, 'N_max': 500,
                'P_min': 150, 'P_max': 250,
                'K_min': 300, 'K_max': 600,
                'description': 'Prefers acidic to neutral soils with high water availability'
            },
            'Onion': {
                'pH_min': 6.0, 'pH_max': 7.0,
                'N_min': 150, 'N_max': 300,
                'P_min': 40, 'P_max': 80,
                'K_min': 150, 'K_max': 250,
                'description': 'Needs well-drained soils and moderate fertility',
                'seasons': ['autumn', 'winter'],
                'temperature_range': '13-24°C'
            },
            'Garlic': {
                'pH_min': 6.0, 'pH_max': 7.0,
                'N_min': 120, 'N_max': 220,
                'P_min': 40, 'P_max': 80,
                'K_min': 150, 'K_max': 250,
                'description': 'Prefers neutral soils and moderate nutrient levels'
            },
            'Brinjal': {
                'pH_min': 5.5, 'pH_max': 6.8,
                'N_min': 150, 'N_max': 250,
                'P_min': 60, 'P_max': 90,
                'K_min': 150, 'K_max': 250,
                'description': 'Grows well in warm, slightly acidic soils with good fertility'
            },
            'Sunflower': {
                'pH_min': 6.0, 'pH_max': 7.5,
                'N_min': 80, 'N_max': 150,
                'P_min': 30, 'P_max': 60,
                'K_min': 80, 'K_max': 120,
                'description': 'Suitable for sunny, well-drained soils with moderate fertility'
            },
            'Cabbage': {
                'pH_min': 6.0, 'pH_max': 7.5,
                'N_min': 150, 'N_max': 300,
                'P_min': 30, 'P_max': 60,
                'K_min': 200, 'K_max': 400,
                'description': 'Prefers fertile, well-drained soils with pH 6.0-7.5'
            },
            'Carrot': {
                'pH_min': 6.0, 'pH_max': 7.0,
                'N_min': 100, 'N_max': 200,
                'P_min': 30, 'P_max': 60,
                'K_min': 150, 'K_max': 300,
                'description': 'Needs loose, well-drained sandy loam soils'
            },
            'Cucumber': {
                'pH_min': 6.0, 'pH_max': 7.0,
                'N_min': 150, 'N_max': 250,
                'P_min': 30, 'P_max': 60,
                'K_min': 150, 'K_max': 300,
                'description': 'Prefers warm, fertile soils with good drainage',
                'seasons': ['summer', 'spring'],
                'temperature_range': '20-30°C'
            },
            'Lettuce': {
                'pH_min': 6.0, 'pH_max': 7.0,
                'N_min': 100, 'N_max': 200,
                'P_min': 20, 'P_max': 40,
                'K_min': 150, 'K_max': 250,
                'description': 'Grows best in fertile, moist soils with neutral pH'
            },
            'Beans': {
                'pH_min': 6.0, 'pH_max': 7.5,
                'N_min': 100, 'N_max': 200,
                'P_min': 20, 'P_max': 50,
                'K_min': 100, 'K_max': 200,
                'description': 'Tolerates wide pH range, needs well-drained soils'
            },
            'Peas': {
                'pH_min': 6.0, 'pH_max': 7.5,
                'N_min': 100, 'N_max': 200,
                'P_min': 20, 'P_max': 50,
                'K_min': 100, 'K_max': 200,
                'description': 'Prefers cool, well-drained soils with moderate fertility'
            },
            'Oat': {
                'pH_min': 5.5, 'pH_max': 7.5,
                'N_min': 80, 'N_max': 150,
                'P_min': 15, 'P_max': 40,
                'K_min': 80, 'K_max': 150,
                'description': 'Tolerates acidic soils and moderate nutrient levels'
            },
            'Sorghum': {
                'pH_min': 5.5, 'pH_max': 7.5,
                'N_min': 100, 'N_max': 200,
                'P_min': 15, 'P_max': 40,
                'K_min': 100, 'K_max': 200,
                'description': 'Drought-tolerant crop suitable for various soil types'
            },
            'Spinach': {
                'pH_min': 6.0, 'pH_max': 7.5,
                'N_min': 150, 'N_max': 250,
                'P_min': 30, 'P_max': 60,
                'K_min': 150, 'K_max': 250,
                'description': 'Prefers rich, moist soils with good organic matter',
                'seasons': ['winter', 'spring', 'autumn'],
                'temperature_range': '5-15°C'
            },
            'Pepper': {
                'pH_min': 6.0, 'pH_max': 6.8,
                'N_min': 150, 'N_max': 250,
                'P_min': 40, 'P_max': 80,
                'K_min': 150, 'K_max': 300,
                'description': 'Needs warm, fertile soils with excellent drainage',
                'seasons': ['summer', 'spring'],
                'temperature_range': '21-29°C'
            },
            'Lentils': {
                'pH_min': 6.0, 'pH_max': 8.0,
                'N_min': 100, 'N_max': 200,
                'P_min': 20, 'P_max': 50,
                'K_min': 100, 'K_max': 200,
                'description': 'Tolerates alkaline soils and moderate drought conditions'
            },
            'Rye': {
                'pH_min': 5.0, 'pH_max': 7.5,
                'N_min': 80, 'N_max': 150,
                'P_min': 15, 'P_max': 40,
                'K_min': 80, 'K_max': 150,
                'description': 'Tolerates acidic soils and poor fertility conditions'
            },
            'Apple': {
                'pH_min': 6.0, 'pH_max': 7.5,
                'N_min': 100, 'N_max': 200,
                'P_min': 50, 'P_max': 100,
                'K_min': 150, 'K_max': 300,
                'description': 'Prefers slightly acidic to neutral soils with good drainage'
            },
            'Mango': {
                'pH_min': 5.5, 'pH_max': 7.5,
                'N_min': 150, 'N_max': 300,
                'P_min': 50, 'P_max': 100,
                'K_min': 200, 'K_max': 400,
                'description': 'Tropical fruit requiring warm climate and well-drained soils'
            },
            'Orange': {
                'pH_min': 6.0, 'pH_max': 8.0,
                'N_min': 120, 'N_max': 250,
                'P_min': 40, 'P_max': 80,
                'K_min': 150, 'K_max': 300,
                'description': 'Citrus fruit tolerating slightly alkaline soils'
            },
            'Grapes': {
                'pH_min': 5.5, 'pH_max': 7.5,
                'N_min': 100, 'N_max': 200,
                'P_min': 30, 'P_max': 60,
                'K_min': 200, 'K_max': 400,
                'description': 'Prefers well-drained soils with moderate fertility'
            },
            'Papaya': {
                'pH_min': 5.5, 'pH_max': 7.0,
                'N_min': 200, 'N_max': 400,
                'P_min': 60, 'P_max': 120,
                'K_min': 250, 'K_max': 500,
                'description': 'Tropical fruit requiring high nutrients and warm conditions'
            },
            'Pineapple': {
                'pH_min': 5.5, 'pH_max': 6.5,
                'N_min': 150, 'N_max': 300,
                'P_min': 40, 'P_max': 80,
                'K_min': 200, 'K_max': 400,
                'description': 'Prefers acidic soils with good water retention'
            },
            'Guava': {
                'pH_min': 5.5, 'pH_max': 8.0,
                'N_min': 100, 'N_max': 200,
                'P_min': 30, 'P_max': 60,
                'K_min': 100, 'K_max': 250,
                'description': 'Hardy tropical fruit tolerating wide pH range'
            },
            'Lemon': {
                'pH_min': 5.5, 'pH_max': 8.5,
                'N_min': 130, 'N_max': 280,
                'P_min': 45, 'P_max': 90,
                'K_min': 160, 'K_max': 320,
                'description': 'Citrus fruit with wide pH tolerance and moderate fertility needs'
            },
            'Strawberry': {
                'pH_min': 6.0, 'pH_max': 7.0,
                'N_min': 120, 'N_max': 240,
                'P_min': 40, 'P_max': 80,
                'K_min': 180, 'K_max': 360,
                'description': 'Berry crop preferring rich, well-draining soils'
            },
            'Coconut': {
                'pH_min': 5.5, 'pH_max': 7.5,
                'N_min': 180, 'N_max': 360,
                'P_min': 40, 'P_max': 80,
                'K_min': 240, 'K_max': 480,
                'description': 'Tropical fruit requiring warm climate and good drainage'
            },
            'Pomegranate': {
                'pH_min': 5.5, 'pH_max': 8.0,
                'N_min': 100, 'N_max': 200,
                'P_min': 35, 'P_max': 70,
                'K_min': 150, 'K_max': 300,
                'description': 'Drought-tolerant fruit with wide pH tolerance'
            },
            'Radish': {
                'pH_min': 6.0, 'pH_max': 7.5,
                'N_min': 80, 'N_max': 150,
                'P_min': 25, 'P_max': 50,
                'K_min': 120, 'K_max': 200,
                'description': 'Fast-growing root vegetable with minimal nutrient needs'
            },
            'Cauliflower': {
                'pH_min': 6.0, 'pH_max': 7.5,
                'N_min': 150, 'N_max': 300,
                'P_min': 35, 'P_max': 70,
                'K_min': 180, 'K_max': 350,
                'description': 'Brassica crop requiring high nitrogen for curd development'
            },
            'Broccoli': {
                'pH_min': 6.0, 'pH_max': 7.5,
                'N_min': 150, 'N_max': 300,
                'P_min': 40, 'P_max': 80,
                'K_min': 200, 'K_max': 400,
                'description': 'Cold-season brassica with high nutrient requirements'
            },
            'Pumpkin': {
                'pH_min': 6.0, 'pH_max': 7.5,
                'N_min': 150, 'N_max': 250,
                'P_min': 30, 'P_max': 60,
                'K_min': 200, 'K_max': 350,
                'description': 'Cucurbitaceous vine crop preferring warm weather'
            },
            'Okra': {
                'pH_min': 5.8, 'pH_max': 7.5,
                'N_min': 120, 'N_max': 200,
                'P_min': 30, 'P_max': 60,
                'K_min': 120, 'K_max': 250,
                'description': 'Heat-loving vegetable tolerating sandy soils'
            },
            'Green Beans': {
                'pH_min': 6.0, 'pH_max': 7.5,
                'N_min': 100, 'N_max': 180,
                'P_min': 25, 'P_max': 50,
                'K_min': 100, 'K_max': 200,
                'description': 'Legume vegetable with moderate fertility needs'
            },
            'Beetroot': {
                'pH_min': 6.0, 'pH_max': 7.5,
                'N_min': 100, 'N_max': 200,
                'P_min': 30, 'P_max': 60,
                'K_min': 150, 'K_max': 300,
                'description': 'Root vegetable preferring neutral soils with good drainage'
            },
            'Turnip': {
                'pH_min': 6.0, 'pH_max': 7.5,
                'N_min': 100, 'N_max': 180,
                'P_min': 25, 'P_max': 50,
                'K_min': 120, 'K_max': 250,
                'description': 'Cool-season root crop tolerating poor soils'
            },
            'Bitter Gourd': {
                'pH_min': 5.8, 'pH_max': 7.0,
                'N_min': 120, 'N_max': 220,
                'P_min': 30, 'P_max': 60,
                'K_min': 150, 'K_max': 280,
                'description': 'Tropical cucurbitaceous vegetable with medicinal properties'
            },
            'Capsicum': {
                'pH_min': 6.0, 'pH_max': 6.8,
                'N_min': 150, 'N_max': 250,
                'P_min': 40, 'P_max': 80,
                'K_min': 180, 'K_max': 320,
                'description': 'Bell pepper variety requiring warm climate and high fertility'
            },
            'Eggplant': {
                'pH_min': 5.5, 'pH_max': 6.8,
                'N_min': 150, 'N_max': 250,
                'P_min': 60, 'P_max': 90,
                'K_min': 150, 'K_max': 250,
                'description': 'Heat-loving nightshade crop with high phosphorus needs'
            },
            'Zucchini': {
                'pH_min': 6.0, 'pH_max': 7.0,
                'N_min': 140, 'N_max': 240,
                'P_min': 35, 'P_max': 65,
                'K_min': 180, 'K_max': 320,
                'description': 'Summer squash crop requiring warm soil and regular watering'
            },
            'Kale': {
                'pH_min': 6.0, 'pH_max': 7.5,
                'N_min': 150, 'N_max': 300,
                'P_min': 30, 'P_max': 60,
                'K_min': 180, 'K_max': 360,
                'description': 'Leafy brassica rich in nutrients, tolerates cold'
            },
            'Celery': {
                'pH_min': 6.0, 'pH_max': 7.5,
                'N_min': 150, 'N_max': 250,
                'P_min': 40, 'P_max': 80,
                'K_min': 200, 'K_max': 350,
                'description': 'Moisture-loving vegetable requiring cool temperatures'
            }
        }
        
        # Seasonal classification for vegetables
        self.seasonal_vegetables = {
            'spring': ['Peas', 'Beans', 'Lettuce', 'Spinach', 'Cabbage', 'Broccoli', 'Kale', 'Carrot', 'Turnip', 'Radish', 'Beetroot', 'Celery'],
            'summer': ['Tomato', 'Brinjal', 'Pepper', 'Cucumber', 'Pumpkin', 'Okra', 'Zucchini', 'Capsicum', 'Bitter Gourd', 'Eggplant', 'Green Beans'],
            'autumn': ['Onion', 'Garlic', 'Cauliflower', 'Broccoli', 'Spinach', 'Lettuce', 'Cabbage', 'Radish', 'Turnip'],
            'winter': ['Potato', 'Carrot', 'Radish', 'Turnip', 'Beetroot', 'Broccoli', 'Cauliflower', 'Spinach', 'Lettuce', 'Kale', 'Onion', 'Garlic', 'Cabbage']
        }
        
        # Agricultural seasons (India-specific)
        self.agricultural_seasons = {
            'kharif': ['Rice', 'Cotton', 'Corn', 'Okra', 'Tomato'],  # June-October
            'rabi': ['Wheat', 'Barley', 'Chickpea', 'Mustard', 'Potato', 'Onion', 'Garlic', 'Cabbage', 'Cauliflower'],  # October-March
            'zaid': ['Cucumber', 'Pumpkin', 'Watermelon', 'Muskmelon']  # March-June
        }
    
    def get_vegetables_by_season(self, season: str) -> List[str]:
        """Get all vegetables suitable for a specific season"""
        if season.lower() in self.seasonal_vegetables:
            return self.seasonal_vegetables[season.lower()]
        return []
    
    def get_vegetables_by_agricultural_season(self, ag_season: str) -> List[str]:
        """Get crops suitable for agricultural season (kharif, rabi, zaid)"""
        if ag_season.lower() in self.agricultural_seasons:
            return self.agricultural_seasons[ag_season.lower()]
        return []
    
    def recommend_seasonal(self, soil_properties: Dict, season: str, top_n: int = 5) -> List[Dict]:
        """Recommend crops suitable for a specific season and soil properties"""
        seasonal_crops = self.get_vegetables_by_season(season)
        recommendations = []
        
        for crop, requirements in self.crop_requirements.items():
            if crop in seasonal_crops:
                score = self._calculate_suitability(soil_properties, requirements)
                recommendations.append({
                    'crop': crop,
                    'suitability_score': score,
                    'requirements': requirements,
                    'description': requirements['description'],
                    'season': season,
                    'temperature_range': requirements.get('temperature_range', 'Variable')
                })
        
        recommendations.sort(key=lambda x: x['suitability_score'], reverse=True)
        return recommendations[:top_n]
    
    def recommend_by_agricultural_season(self, soil_properties: Dict, ag_season: str, top_n: int = 5) -> List[Dict]:
        """Recommend crops for agricultural season"""
        ag_crops = self.get_vegetables_by_agricultural_season(ag_season)
        recommendations = []
        
        for crop, requirements in self.crop_requirements.items():
            if crop in ag_crops:
                score = self._calculate_suitability(soil_properties, requirements)
                recommendations.append({
                    'crop': crop,
                    'suitability_score': score,
                    'requirements': requirements,
                    'description': requirements['description'],
                    'ag_season': ag_season
                })
        
        recommendations.sort(key=lambda x: x['suitability_score'], reverse=True)
        return recommendations[:top_n]
    
    def recommend(self, soil_properties: Dict, top_n: int = 3) -> List[Dict]:
        """Recommend top N crops based on soil properties"""
        recommendations = []
        
        for crop, requirements in self.crop_requirements.items():
            score = self._calculate_suitability(soil_properties, requirements)
            recommendations.append({
                'crop': crop,
                'suitability_score': score,
                'requirements': requirements,
                'description': requirements['description']
            })
        
        # Sort by score (descending)
        recommendations.sort(key=lambda x: x['suitability_score'], reverse=True)
        
        return recommendations[:top_n]
    
    def _calculate_suitability(self, soil_props: Dict, crop_req: Dict) -> float:
        """Calculate suitability score for a crop"""
        score = 1.0
        
        # pH score (most important)
        pH = soil_props.get('pH', 6.5)
        if crop_req['pH_min'] <= pH <= crop_req['pH_max']:
            pH_score = 1.0
        else:
            # Calculate how far outside the range
            if pH < crop_req['pH_min']:
                pH_score = max(0, 1 - (crop_req['pH_min'] - pH) / 2)
            else:
                pH_score = max(0, 1 - (pH - crop_req['pH_max']) / 2)
        score *= pH_score
        
        # Nitrogen score
        N = soil_props.get('N', 200)
        N_optimal = (crop_req['N_min'] + crop_req['N_max']) / 2
        N_range = crop_req['N_max'] - crop_req['N_min']
        if N_range > 0:
            N_score = 1 - min(1, abs(N - N_optimal) / N_range)
        else:
            N_score = 1.0
        score *= (0.7 + 0.3 * N_score)
        
        # Phosphorus score
        P = soil_props.get('P', 30)
        P_optimal = (crop_req['P_min'] + crop_req['P_max']) / 2
        P_range = crop_req['P_max'] - crop_req['P_min']
        if P_range > 0:
            P_score = 1 - min(1, abs(P - P_optimal) / P_range)
        else:
            P_score = 1.0
        score *= (0.7 + 0.3 * P_score)
        
        # Potassium score
        K = soil_props.get('K', 200)
        K_optimal = (crop_req['K_min'] + crop_req['K_max']) / 2
        K_range = crop_req['K_max'] - crop_req['K_min']
        if K_range > 0:
            K_score = 1 - min(1, abs(K - K_optimal) / K_range)
        else:
            K_score = 1.0
        score *= (0.7 + 0.3 * K_score)
        
        return score
    
    def get_crop_details(self, crop_name: str) -> Optional[Dict]:
        """Get detailed requirements for a specific crop"""
        return self.crop_requirements.get(crop_name)
    
    def list_all_crops(self) -> List[str]:
        """List all available crops"""
        return list(self.crop_requirements.keys())
    
    def get_soil_requirements(self, crop_name: str) -> Dict:
        """Get optimal soil requirements for a crop"""
        if crop_name not in self.crop_requirements:
            raise ValueError(f"Crop {crop_name} not found")
        
        req = self.crop_requirements[crop_name]
        return {
            'optimal_pH': (req['pH_min'] + req['pH_max']) / 2,
            'pH_range': f"{req['pH_min']} - {req['pH_max']}",
            'N_range': f"{req['N_min']} - {req['N_max']} mg/kg",
            'P_range': f"{req['P_min']} - {req['P_max']} mg/kg",
            'K_range': f"{req['K_min']} - {req['K_max']} mg/kg"
        }


if __name__ == '__main__':
    # Example usage
    recommender = CropRecommender()
    
    # Sample soil properties
    soil_properties = {
        'N': 250,
        'P': 45,
        'K': 200,
        'pH': 6.5
    }
    
    print("Soil Properties:")
    print(f"  pH: {soil_properties['pH']}")
    print(f"  N: {soil_properties['N']} mg/kg")
    print(f"  P: {soil_properties['P']} mg/kg")
    print(f"  K: {soil_properties['K']} mg/kg")
    
    print("\nTop Crop Recommendations:")
    recommendations = recommender.recommend(soil_properties, top_n=5)
    
    for i, rec in enumerate(recommendations, 1):
        print(f"\n{i}. {rec['crop']}")
        print(f"   Suitability: {rec['suitability_score']*100:.1f}%")
        print(f"   {rec['description']}")