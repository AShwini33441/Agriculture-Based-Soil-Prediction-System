"""
Main Training Script
Run this script to train all models and generate outputs
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.loader import SoilDataLoader
from src.data.preprocessor import SoilPreprocessor
from src.models.trainer import ModelTrainer
from src.models.predictor import SoilPredictor
from src.models.recommender import CropRecommender
from src.models.ai_recommender import AICropRecommender
from src.models.anomaly_detector import SoilAnomalyDetector
from src.models.fertilizer_advisor import FertilizerAdvisor
from src.utils.weather_alerts import WeatherAlertSystem, WeatherSimulator
from src.visualization.visualizer import SoilVisualizer

# Try to import deep learning modules
DeepLearningTrainer = None
AutoMLOptimizer = None
DL_AVAILABLE = False

try:
    from src.models.deep_learning import DeepLearningTrainer as DLTrainer
    DeepLearningTrainer = DLTrainer
    DL_AVAILABLE = True
except ImportError as e:
    print(f"Deep learning modules not available: {e}")
import numpy as np
import pandas as pd 

# Create output directories
os.makedirs('outputs/figures', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('data/raw', exist_ok=True)


def main():
    print("=" * 60)
    print("SOIL PREDICTION SYSTEM - ML TRAINING PIPELINE")
    print("=" * 60)
    
    # ============================================
    # Step 1: Load Data
    # ============================================
    print("\n[STEP 1] Loading Data...")
    loader = SoilDataLoader('data/raw')
    
    # Generate synthetic data (or load from file)
    df = loader.generate_synthetic_data(n_samples=2000, seed=42)
    
    # Save raw data
    loader.save_to_csv(df, 'soil_data.csv')
    print(f"Generated {len(df)} samples with {len(df.columns)} features")
    
    # ============================================
    # Step 2: Preprocess Data
    # ============================================
    print("\n[STEP 2] Preprocessing Data...")
    preprocessor = SoilPreprocessor()
    processed = preprocessor.process(df, target_column='crop_yield')
    
    X = processed['X']
    y = processed['y']
    feature_names = processed['feature_names']
    
    print(f"Features: {feature_names}")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    
    # ============================================
    # Step 3: Split Data
    # ============================================
    print("\n[STEP 3] Splitting Data...")
    X_train, X_test, y_train, y_test = preprocessor.split_data(
        X, y, test_size=0.2, random_state=42
    )
    
    # ============================================
    # Step 4: Train Models
    # ============================================
    print("\n[STEP 4] Training ML Models...")
    trainer = ModelTrainer('models')
    trainer.train_all_models(X_train, y_train)
    
    # Save all models
    trainer.save_all_models()
    
    # ============================================
    # Step 5: Evaluate Models
    # ============================================
    print("\n[STEP 5] Evaluating Models...")
    results = trainer.evaluate_all_models(X_test, y_test)
    
    print("\n" + "=" * 60)
    print("MODEL PERFORMANCE COMPARISON")
    print("=" * 60)
    print(results.to_string(index=False))
    
    # Get best model
    best_name, best_model, best_metrics = trainer.get_best_model()
    print(f"\nBest Model: {best_name}")
    print(f"  R² Score: {best_metrics['R2 Score']:.4f}")
    print(f"  RMSE: {best_metrics['RMSE']:.4f}")
    print(f"  MAE: {best_metrics['MAE']:.4f}")
    
    # Save results
    results.to_csv('outputs/model_comparison.csv', index=False)
    print("\nSaved model comparison to outputs/model_comparison.csv")
    
    # ============================================
    # Step 5b: Train Deep Learning Model (AI)
    # ============================================
    if DL_AVAILABLE and DeepLearningTrainer is not None:
        print("\n[STEP 5b] Training Deep Learning Model (AI)...")
        try:
            dl_trainer = DeepLearningTrainer()
            dl_trainer.train(X_train, y_train, X_test, y_test, epochs=100, batch_size=32)
            
            # Evaluate DL model
            dl_predictions = dl_trainer.predict(X_test)
            from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
            dl_r2 = r2_score(y_test, dl_predictions)
            dl_rmse = np.sqrt(mean_squared_error(y_test, dl_predictions))
            dl_mae = mean_absolute_error(y_test, dl_predictions)
            
            print(f"\nDeep Learning Model Performance:")
            print(f"  R² Score: {dl_r2:.4f}")
            print(f"  RMSE: {dl_rmse:.4f}")
            print(f"  MAE: {dl_mae:.4f}")
            
            # Save DL model
            dl_trainer.save_model('models/deep_learning_model.pt')
            print("Saved deep learning model to models/deep_learning_model.pt")
        except Exception as e:
            print(f"Deep learning training failed: {e}")
    
    # ============================================
    # Step 5c: AutoML Hyperparameter Optimization
    # ============================================
    if DL_AVAILABLE and AutoMLOptimizer is not None:
        print("\n[STEP 5c] Running AutoML Optimization...")
        try:
            optimizer = AutoMLOptimizer(n_trials=10)
            opt_results = optimizer.optimize(X_train, y_train, X_test, y_test)
            if 'best_params' in opt_results:
                print(f"Best hyperparameters: {opt_results['best_params']}")
                print(f"Best score: {opt_results['best_score']:.4f}")
        except Exception as e:
            print(f"AutoML optimization failed: {e}")
    
    # ============================================
    # Step 6: Feature Importance
    # ============================================
    print("\n[STEP 6] Analyzing Feature Importance...")
    importance_df = trainer.get_feature_importance(feature_names)
    
    if not importance_df.empty:
        print("\nTop 10 Important Features:")
        print(importance_df.head(10).to_string(index=False))
        importance_df.to_csv('outputs/feature_importance.csv', index=False)
    
    # ============================================
    # Step 7: Visualizations
    # ============================================
    print("\n[STEP 7] Creating Visualizations...")
    visualizer = SoilVisualizer('outputs/figures')
    
    # Feature distributions
    visualizer.plot_feature_distribution(df)
    
    # Correlation matrix
    visualizer.plot_correlation_matrix(df)
    
    # Model comparison
    visualizer.plot_model_comparison(results)
    
    # Feature importance
    if not importance_df.empty:
        visualizer.plot_feature_importance(importance_df)
    
    # Actual vs Predicted (best model)
    y_pred = best_model.predict(X_test)
    visualizer.plot_actual_vs_predicted(y_test, y_pred, best_name)
    
    # Residuals
    visualizer.plot_residuals(y_test, y_pred)
    
    # ============================================
    # Step 8: Crop Recommendation Demo
    # ============================================
    print("\n[STEP 8] Crop Recommendation Demo...")
    recommender = CropRecommender()
    
    # Sample soil properties
    sample_soil = {
        'N': 250,
        'P': 45,
        'K': 200,
        'pH': 6.5
    }
    
    recommendations = recommender.recommend(sample_soil, top_n=5)
    
    print("\nSample Soil Properties:")
    for k, v in sample_soil.items():
        print(f"  {k}: {v}")
    
    print("\nTop 5 Crop Recommendations:")
    for i, rec in enumerate(recommendations, 1):
        print(f"  {i}. {rec['crop']}: {rec['suitability_score']*100:.1f}%")
    
    # Plot recommendations
    visualizer.plot_crop_recommendation(recommendations)
    
    # ============================================
    # Step 8b: AI-Powered Crop Recommendation
    # ============================================
    print("\n[STEP 8b] AI-Powered Crop Recommendation...")
    ai_recommender = AICropRecommender()
    
    # Sample soil properties with more data
    sample_soil_ai = {
        'pH': 6.5,
        'N': 250,
        'P': 45,
        'K': 200,
        'rainfall': 1200,
        'temperature': 25
    }
    
    ai_recommendations = ai_recommender.recommend(sample_soil_ai)
    
    print("\nAI Crop Recommendation Results:")
    print(f"  Primary: {ai_recommendations['primary_recommendation']}")
    print(f"  Confidence: {ai_recommendations['confidence']}%")
    print(f"  ML Consensus: {ai_recommendations['ml_consensus']}")
    print("\nTop Alternatives:")
    for alt in ai_recommendations['alternatives']:
        print(f"  - {alt['crop']}: {alt['suitability']}%")
    
    # ============================================
    # Step 8c: Anomaly Detection & Soil Health
    # ============================================
    print("\n[STEP 8c] Anomaly Detection & Soil Health Check...")
    
    # Train anomaly detector on normal data
    anomaly_detector = SoilAnomalyDetector(contamination=0.05)
    anomaly_detector.fit(X, feature_names)
    
    # Create sample soil data for anomaly detection
    sample_for_anomaly = {}
    for i, fname in enumerate(feature_names):
        # Generate reasonable sample values based on feature statistics
        col_data = X[:, i] if i < X.shape[1] else y
        sample_for_anomaly[fname] = float(np.mean(col_data))
    
    health_report = anomaly_detector.check_soil_health(sample_for_anomaly)
    
    print(f"\nSoil Health Report:")
    print(f"  Health Score: {health_report['health_score']}/100")
    print(f"  Status: {health_report['status'].upper()}")
    print(f"  Anomaly Detected: {health_report['is_anomaly']}")
    
    if health_report['alerts']:
        print("\n  Alerts:")
        for alert in health_report['alerts']:
            print(f"    - [{alert['severity'].upper()}] {alert['message']}")
            print(f"      Recommendation: {alert['recommendation']}")
    
    # ============================================
    # Step 8d: Weather Alerts
    # ============================================
    print("\n[STEP 8d] Weather Alert System...")
    
    # Generate sample weather data
    weather_sim = WeatherSimulator(seed=42)
    current_weather = weather_sim.generate_current_weather(season='spring')
    
    # Get weather alerts
    weather_system = WeatherAlertSystem()
    weather_alerts = weather_system.get_weather_alerts(current_weather)
    
    print(f"\nCurrent Weather Conditions:")
    print(f"  Temperature: {current_weather['temperature']}°C")
    print(f"  Rainfall: {current_weather['rainfall']}mm")
    print(f"  Humidity: {current_weather['humidity']}%")
    print(f"  Wind: {current_weather['wind_speed']}km/h")
    print(f"  UV Index: {current_weather['uv_index']}")
    
    print(f"\nWeather Risk Level: {weather_alerts['risk_level'].upper()}")
    
    if weather_alerts['alerts']:
        print("\n  ALERTS:")
        for alert in weather_alerts['alerts']:
            print(f"    {alert['icon']} [{alert['severity'].upper()}] {alert['message']}")
    
    if weather_alerts['warnings']:
        print("\n  Warnings:")
        for warning in weather_alerts['warnings']:
            print(f"    {warning['icon']} {warning['message']}")
    
    print(f"\n  Recommendations:")
    for rec in weather_alerts['recommendations'][:3]:
        print(f"    • {rec}")
    
    print(f"\n  Planting Advice: {weather_alerts['planting_advice']}")
    print(f"  Irrigation Advice: {weather_alerts['irrigation_advice']}")
    
    # Generate and display forecast
    print("\n  7-Day Weather Forecast:")
    forecast = weather_sim.generate_forecast(days=7, season='spring')
    forecast_alerts = weather_system.get_forecast_alerts(forecast)
    
    for day in forecast_alerts['daily_summary']:
        print(f"    Day {day['day']}: {day['summary']} (Risk: {day['risk']})")
    
    print(f"\n  Forecast Trends:")
    print(f"    Temperature: {forecast_alerts['trends']['temperature_trend']}")
    print(f"    Rainfall: {forecast_alerts['trends']['rainfall_trend']}")
    print(f"    Expected rainfall: {forecast_alerts['trends']['expected_rainfall']}mm")
    
    # ============================================
    # Step 8e: Fertilizer & Crop Health Advisor
    # ============================================
    print("\n[STEP 8e] Fertilizer & Crop Health Advisor...")
    
    fertilizer_advisor = FertilizerAdvisor()
    
    # Use the sample soil from recommendations
    sample_soil_for_fert = {
        'pH': 6.5,
        'N': 180,    # Slightly deficient
        'P': 35,     # Moderate
        'K': 200     # Adequate
    }
    
    # Get recommendations for the recommended crop
    recommended_crop = ai_recommendations['primary_recommendation']
    fert_recommendations = fertilizer_advisor.recommend(
        soil_data=sample_soil_for_fert,
        crop=recommended_crop,
        field_area_hectares=1.0,
        health_score=health_report['health_score'],
        season='kharif'
    )
    
    print(f"\nFertilizer & Crop Health Recommendations for {recommended_crop}:")
    print(f"  Soil Health Score: {fert_recommendations['health_score']}/100 ({fert_recommendations['health_status']})")
    
    print("\n  Current Soil Nutrients (mg/kg):")
    for nutrient, value in fert_recommendations['current_nutrients'].items():
        print(f"    {nutrient}: {value}")
    
    print("\n  Nutrient Deficits (kg/hectare):")
    for deficit, value in fert_recommendations['nutrient_deficits'].items():
        if value > 0:
            print(f"    {deficit}: {value}")
    
    print("\n  Recommended Fertilizers:")
    for fert in fert_recommendations['recommended_fertilizers']:
        print(f"    • {fert['fertilizer']}: {fert['quantity']} {fert['unit']}")
        print(f"      Application: {fert['application_type']} | Cost: {fert['cost_level']}")
    
    print("\n  Fertilizer Application Schedule:")
    for i, schedule in enumerate(fert_recommendations['application_schedule'], 1):
        print(f"    {i}. [{schedule['timing']}]")
        print(f"       {schedule['application']}")
    
    print("\n  Soil Health Improvement Tips:")
    for i, tip in enumerate(fert_recommendations['soil_health_tips'], 1):
        print(f"    {i}. {tip}")
    
    print("\n  Crop Health Maintenance Measures:")
    for i, measure in enumerate(fert_recommendations['crop_health_measures'], 1):
        print(f"    {i}. {measure}")
    
    if fert_recommendations['warnings']:
        print("\n  ⚠️ CRITICAL ALERTS:")
        for warning in fert_recommendations['warnings']:
            print(f"    {warning}")
    
    # ============================================
    # Step 9: Prediction Demo
    # ============================================
    print("\n[STEP 9] Prediction Demo...")
    predictor = SoilPredictor(model_name=best_name)
    
    # Load best model
    model_path = f"models/{best_name.lower().replace(' ', '_')}_model.pkl"
    if os.path.exists(model_path):
        predictor.load_model(model_path)
        
        # Sample prediction
        sample_features = [250, 45, 200, 6.5, 0.5, 1.2, 20, 2.0, 10, 1.5, 8, 1.0]
        result = predictor.predict(sample_features)
        
        print(f"\nPrediction Result:")
        print(f"  Predicted Yield: {result['predicted_yield']:.4f}")
        print(f"  Model Used: {result['model_used']}")
        print(f"  Confidence: {result['confidence']}")   
    # ============================================
    # Complete
    # ============================================
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print("\nOutputs generated:")
    print("  - models/ (trained model files)")
    print("  - outputs/model_comparison.csv")
    print("  - outputs/feature_importance.csv")
    print("  - outputs/figures/ (visualization plots)")
    
    visualizer.close_all()


if __name__ == '__main__':
    main()