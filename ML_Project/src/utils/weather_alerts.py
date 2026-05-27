"""
Weather Alert Module
Provides weather-based alerts and recommendations for farming
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


class WeatherAlertSystem:
    """Weather alert and forecasting system for agriculture"""
    
    def __init__(self):
        self.weather_thresholds = self._init_thresholds()
        self.alerts = []
        
    def _init_thresholds(self) -> Dict:
        """Initialize weather thresholds for alerts"""
        return {
            'temperature': {
                'critical_low': 0,      # °C - frost danger
                'low': 10,             # °C - too cold for most crops
                'high': 35,            # °C - heat stress
                'critical_high': 40,   # °C - severe heat
            },
            'rainfall': {
                'drought': 0,              # mm - no rain
                'low': 5,                  # mm/day - insufficient
                'optimal_min': 10,         # mm/day - minimum optimal
                'optimal_max': 50,         # mm/day - maximum optimal
                'flood': 100,              # mm/day - flood risk
            },
            'humidity': {
                'low': 30,             # % - too dry
                'optimal_min': 50,     # % - minimum optimal
                'optimal_max': 80,     # % - maximum optimal
                'high': 90,            # % - too humid (disease risk)
            },
            'wind': {
                'calm': 0,             # km/h
                'moderate': 20,        # km/h
                'strong': 40,          # km/h - crop damage
                'severe': 60,          # km/h - severe damage
            },
            'uv_index': {
                'low': 0,
                'moderate': 3,
                'high': 6,
                'very_high': 8,
                'extreme': 11,
            }
        }
    
    def get_weather_alerts(self, weather_data: Dict) -> Dict:
        """
        Generate weather-based alerts
        
        Args:
            weather_data: Dictionary with weather parameters
                - temperature: float (°C)
                - rainfall: float (mm/day)
                - humidity: float (%)
                - wind_speed: float (km/h)
                - uv_index: float
                - forecast_days: int (optional)
        
        Returns:
            Dictionary with alerts and recommendations
        """
        alerts = []
        warnings_list = []
        recommendations = []
        
        # Temperature alerts
        temp_alerts = self._check_temperature(weather_data.get('temperature', 20))
        alerts.extend(temp_alerts['alerts'])
        warnings_list.extend(temp_alerts['warnings'])
        recommendations.extend(temp_alerts['recommendations'])
        
        # Rainfall alerts
        rain_alerts = self._check_rainfall(weather_data.get('rainfall', 0))
        alerts.extend(rain_alerts['alerts'])
        warnings_list.extend(rain_alerts['warnings'])
        recommendations.extend(rain_alerts['recommendations'])
        
        # Humidity alerts
        humid_alerts = self._check_humidity(weather_data.get('humidity', 50))
        alerts.extend(humid_alerts['alerts'])
        warnings_list.extend(humid_alerts['warnings'])
        recommendations.extend(humid_alerts['recommendations'])
        
        # Wind alerts
        wind_alerts = self._check_wind(weather_data.get('wind_speed', 0))
        alerts.extend(wind_alerts['alerts'])
        warnings_list.extend(wind_alerts['warnings'])
        recommendations.extend(wind_alerts['recommendations'])
        
        # UV alerts
        uv_alerts = self._check_uv(weather_data.get('uv_index', 5))
        alerts.extend(uv_alerts['alerts'])
        warnings_list.extend(uv_alerts['warnings'])
        recommendations.extend(uv_alerts['recommendations'])
        
        # Calculate overall risk level
        risk_level = self._calculate_risk_level(alerts)
        
        return {
            'alerts': alerts,
            'warnings': warnings_list,
            'recommendations': recommendations,
            'risk_level': risk_level,
            'weather_summary': self._generate_summary(weather_data),
            'planting_advice': self._get_planting_advice(weather_data),
            'irrigation_advice': self._get_irrigation_advice(weather_data)
        }
    
    def _check_temperature(self, temperature: float) -> Dict:
        """Check temperature thresholds"""
        alerts = []
        warnings_list = []
        recommendations = []
        
        thresholds = self.weather_thresholds['temperature']
        
        if temperature <= thresholds['critical_low']:
            alerts.append({
                'type': 'frost',
                'severity': 'critical',
                'message': f"FROST WARNING: Temperature {temperature}°C - severe frost expected",
                'icon': '❄️'
            })
            recommendations.append("Cover sensitive crops immediately / Move potted plants indoors")
        elif temperature <= thresholds['low']:
            warnings_list.append({
                'type': 'cold',
                'severity': 'warning',
                'message': f"Cold Alert: {temperature}°C - too cold for most crops",
                'icon': '🥶'
            })
            recommendations.append("Use frost cloth or row covers for protection")
        elif temperature >= thresholds['critical_high']:
            alerts.append({
                'type': 'heat',
                'severity': 'critical',
                'message': f"HEAT EMERGENCY: {temperature}°C - severe heat stress",
                'icon': '🔥'
            })
            recommendations.append("Provide shade cloth / Water frequently / Avoid fertilizer")
        elif temperature >= thresholds['high']:
            warnings_list.append({
                'type': 'hot',
                'severity': 'warning',
                'message': f"Heat Warning: {temperature}°C - heat stress possible",
                'icon': '🌡️'
            })
            recommendations.append("Increase irrigation / Provide partial shade")
        
        return {'alerts': alerts, 'warnings': warnings_list, 'recommendations': recommendations}
    
    def _check_rainfall(self, rainfall: float) -> Dict:
        """Check rainfall thresholds"""
        alerts = []
        warnings_list = []
        recommendations = []
        
        thresholds = self.weather_thresholds['rainfall']
        
        if rainfall == 0:
            alerts.append({
                'type': 'drought',
                'severity': 'critical',
                'message': "DROUGHT CONDITIONS: No rainfall expected",
                'icon': '🏜️'
            })
            recommendations.append("Implement emergency irrigation / Apply mulch to retain moisture")
        elif rainfall < thresholds['low']:
            warnings_list.append({
                'type': 'dry',
                'severity': 'warning',
                'message': f"Low Rainfall: {rainfall}mm - insufficient moisture",
                'icon': '💧'
            })
            recommendations.append("Consider supplemental irrigation")
        elif rainfall > thresholds['flood']:
            alerts.append({
                'type': 'flood',
                'severity': 'critical',
                'message': f"FLOOD RISK: {rainfall}mm - heavy rainfall expected",
                'icon': '🌊'
            })
            recommendations.append("Check drainage / Move vulnerable plants / Avoid field work")
        elif rainfall > thresholds['optimal_max']:
            warnings_list.append({
                'type': 'heavy_rain',
                'severity': 'warning',
                'message': f"Heavy Rain: {rainfall}mm - possible waterlogging",
                'icon': '🌧️'
            })
            recommendations.append("Ensure proper drainage / Avoid fertilizer application")
        
        return {'alerts': alerts, 'warnings': warnings_list, 'recommendations': recommendations}
    
    def _check_humidity(self, humidity: float) -> Dict:
        """Check humidity thresholds"""
        alerts = []
        warnings_list = []
        recommendations = []
        
        thresholds = self.weather_thresholds['humidity']
        
        if humidity < thresholds['low']:
            alerts.append({
                'type': 'low_humidity',
                'severity': 'warning',
                'message': f"Low Humidity: {humidity}% - very dry conditions",
                'icon': '🏜️'
            })
            recommendations.append("Increase irrigation / Use misters for humidity")
        elif humidity > thresholds['high']:
            warnings_list.append({
                'type': 'high_humidity',
                'severity': 'warning',
                'message': f"High Humidity: {humidity}% - disease risk elevated",
                'icon': '💦'
            })
            recommendations.append("Monitor for fungal diseases / Improve air circulation")
        
        return {'alerts': alerts, 'warnings': warnings_list, 'recommendations': recommendations}
    
    def _check_wind(self, wind_speed: float) -> Dict:
        """Check wind speed thresholds"""
        alerts = []
        warnings_list = []
        recommendations = []
        
        thresholds = self.weather_thresholds['wind']
        
        if wind_speed >= thresholds['severe']:
            alerts.append({
                'type': 'storm',
                'severity': 'critical',
                'message': f"SEVERE WEATHER: {wind_speed}km/h winds expected",
                'icon': '💨'
            })
            recommendations.append("Secure loose items / Avoid going outside / Check crop stakes")
        elif wind_speed >= thresholds['strong']:
            warnings_list.append({
                'type': 'strong_wind',
                'severity': 'warning',
                'message': f"Strong Winds: {wind_speed}km/h - crop damage possible",
                'icon': '🌬️'
            })
            recommendations.append("Stake tall plants / Remove loose items / Expect some damage")
        
        return {'alerts': alerts, 'warnings': warnings_list, 'recommendations': recommendations}
    
    def _check_uv(self, uv_index: float) -> Dict:
        """Check UV index thresholds"""
        alerts = []
        warnings_list = []
        recommendations = []
        
        thresholds = self.weather_thresholds['uv_index']
        
        if uv_index >= thresholds['extreme']:
            alerts.append({
                'type': 'uv_extreme',
                'severity': 'warning',
                'message': f"Extreme UV: {uv_index} - avoid sun exposure",
                'icon': '☀️'
            })
            recommendations.append("Limit outdoor work / Wear full protective clothing")
        elif uv_index >= thresholds['very_high']:
            warnings_list.append({
                'type': 'uv_high',
                'severity': 'warning',
                'message': f"Very High UV: {uv_index} - sun protection needed",
                'icon': '🧴'
            })
            recommendations.append("Wear hat and sunscreen / Work in early morning or evening")
        
        return {'alerts': alerts, 'warnings': warnings_list, 'recommendations': recommendations}
    
    def _calculate_risk_level(self, alerts: List) -> str:
        """Calculate overall weather risk level"""
        if not alerts:
            return 'low'
        
        severities = [a.get('severity', 'warning') for a in alerts]
        
        if 'critical' in severities:
            return 'critical'
        elif severities.count('warning') >= 2:
            return 'high'
        else:
            return 'moderate'
    
    def _generate_summary(self, weather_data: Dict) -> Dict:
        """Generate weather summary"""
        return {
            'temperature': weather_data.get('temperature', 'N/A'),
            'rainfall': weather_data.get('rainfall', 'N/A'),
            'humidity': weather_data.get('humidity', 'N/A'),
            'wind': weather_data.get('wind_speed', 'N/A'),
            'uv_index': weather_data.get('uv_index', 'N/A'),
            'conditions': self._get_condition_label(weather_data)
        }
    
    def _get_condition_label(self, weather_data: Dict) -> str:
        """Get overall weather condition label"""
        temp = weather_data.get('temperature', 20)
        rain = weather_data.get('rainfall', 0)
        
        if rain > 50:
            return 'Heavy Rain'
        elif rain > 10:
            return 'Rainy'
        elif temp > 35:
            return 'Hot & Dry'
        elif temp < 10:
            return 'Cold'
        else:
            return 'Normal'
    
    def _get_planting_advice(self, weather_data: Dict) -> str:
        """Get planting recommendations based on weather"""
        temp = weather_data.get('temperature', 20)
        rain = weather_data.get('rainfall', 0)
        
        if temp < 5:
            return "Not recommended: Too cold for germination"
        elif temp > 38:
            return "Not recommended: Too hot, seeds may heat stress"
        elif rain == 0 and temp > 30:
            return "Use irrigation before planting"
        elif rain > 75:
            return "Wait for water to drain before planting"
        else:
            return "Good conditions for planting most crops"
    
    def _get_irrigation_advice(self, weather_data: Dict) -> str:
        """Get irrigation recommendations"""
        temp = weather_data.get('temperature', 20)
        rain = weather_data.get('rainfall', 0)
        humidity = weather_data.get('humidity', 50)
        
        if rain > 50:
            return "No irrigation needed - natural rainfall sufficient"
        elif rain > 10:
            return "Minimal irrigation - check soil moisture"
        elif temp > 35:
            return "Critical: Water twice daily (morning and evening)"
        elif temp > 30 or humidity < 40:
            return "Increase irrigation frequency"
        else:
            return "Normal irrigation schedule"
    
    def get_forecast_alerts(self, forecast: List[Dict]) -> Dict:
        """Get alerts for multi-day weather forecast"""
        all_alerts = []
        daily_summaries = []
        
        for i, day in enumerate(forecast):
            day_alerts = self.get_weather_alerts(day)
            all_alerts.extend(day_alerts['alerts'])
            daily_summaries.append({
                'day': i + 1,
                'date': day.get('date', f'Day {i+1}'),
                'risk': day_alerts['risk_level'],
                'summary': day_alerts['weather_summary']['conditions']
            })
        
        # Identify trends
        trends = self._analyze_forecast_trends(forecast)
        
        return {
            'forecast_alerts': all_alerts,
            'daily_summary': daily_summaries,
            'trends': trends,
            'overall_assessment': self._get_forecast_assessment(daily_summaries)
        }
    
    def _analyze_forecast_trends(self, forecast: List[Dict]) -> Dict:
        """Analyze weather trends"""
        if len(forecast) < 2:
            return {'trend': 'insufficient_data'}
        
        temps = [d.get('temperature', 20) for d in forecast]
        rains = [d.get('rainfall', 0) for d in forecast]
        
        # Temperature trend
        temp_change = temps[-1] - temps[0]
        if temp_change > 5:
            temp_trend = 'warming'
        elif temp_change < -5:
            temp_trend = 'cooling'
        else:
            temp_trend = 'stable'
        
        # Rainfall trend
        total_rain = sum(rains)
        if total_rain > 100:
            rain_trend = 'wet'
        elif total_rain < 20:
            rain_trend = 'dry'
        else:
            rain_trend = 'moderate'
        
        return {
            'temperature_trend': temp_trend,
            'rainfall_trend': rain_trend,
            'expected_rainfall': total_rain
        }
    
    def _get_forecast_assessment(self, daily_summaries: List[Dict]) -> str:
        """Get overall forecast assessment"""
        risk_levels = [d['risk'] for d in daily_summaries]
        
        if 'critical' in risk_levels:
            return "Weather warning: Plan protective measures"
        elif risk_levels.count('high') >= len(risk_levels) // 2:
            return "Monitor conditions closely"
        else:
            return "Generally favorable conditions"


class WeatherSimulator:
    """Simulate realistic weather data for testing"""
    
    def __init__(self, seed: int = 42):
        self.seed = seed
        np.random.seed(seed)
    
    def generate_current_weather(self, season: str = 'spring') -> Dict:
        """Generate realistic current weather"""
        base_temps = {
            'spring': (15, 25),
            'summer': (25, 35),
            'autumn': (10, 20),
            'winter': (0, 10)
        }
        
        temp_min, temp_max = base_temps.get(season, (15, 25))
        temperature = np.random.uniform(temp_min, temp_max)
        
        # Rainfall more likely in spring/winter
        season_rain_prob = {'spring': 0.4, 'summer': 0.2, 'autumn': 0.3, 'winter': 0.5}
        rain_prob = season_rain_prob.get(season, 0.3)
        
        rainfall = 0 if np.random.random() > rain_prob else np.random.uniform(0, 30)
        rainfall = round(rainfall, 1)
        
        return {
            'temperature': round(temperature, 1),
            'rainfall': rainfall,
            'humidity': round(np.random.uniform(40, 90), 1),
            'wind_speed': round(np.random.uniform(0, 30), 1),
            'uv_index': round(np.random.uniform(2, 10), 1),
            'season': season
        }
    
    def generate_forecast(self, days: int = 7, season: str = 'spring') -> List[Dict]:
        """Generate weather forecast"""
        forecast = []
        
        for i in range(days):
            weather = self.generate_current_weather(season)
            weather['date'] = (datetime.now() + timedelta(days=i)).strftime('%Y-%m-%d')
            forecast.append(weather)
        
        return forecast