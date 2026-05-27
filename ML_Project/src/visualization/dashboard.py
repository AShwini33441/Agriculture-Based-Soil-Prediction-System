"""
Streamlit Dashboard for Soil Prediction System
Run with: streamlit run src/visualization/dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.data.loader import SoilDataLoader
from src.data.preprocessor import SoilPreprocessor
from src.models.recommender import CropRecommender
from src.models.fertilizer_advisor import FertilizerAdvisor
from src.utils.weather_alerts import WeatherAlertSystem, WeatherSimulator
from src.utils.disease_warning import CropDiseaseWarningSystem, DiseaseAlertSimulator


# ============================================
# Language Support / भाषा सहायता
# ============================================
LANGUAGES = {
    "English": "en",
    "हिंदी": "hi"
}

# Translation dictionary
TRANSLATIONS = {
    "en": {
        "title": "Agriculture Soil Prediction System",
        "nav": "Navigation",
        "go_to": "Go to",
        "home": "Home",
        "data_explorer": "Data Explorer",
        "crop_recommendation": "Crop Recommendation",
        "crops_catalog": "Crops Catalog",
        "fertilizer_advisory": "Fertilizer Advisory",
        "weather_forecast": "Weather Forecast",
        "model_results": "Model Results",
        "about": "About This Project",
        "features": "Features",
        "quick_stats": "Quick Stats",
        "total_samples": "Total Samples",
        "features_label": "Features",
        "ml_models": "ML Models",
        "crops_supported": "Crops Supported",
        "hint": "Use the sidebar to navigate between different sections",
        "language": "Language",
        "select_language": "Select Language",
        # Data Explorer
        "dataset_overview": "Dataset Overview",
        "statistical_summary": "Statistical Summary",
        "visualizations": "Visualizations",
        "select_feature": "Select Feature to Visualize",
        "frequency": "Frequency",
        "distribution": "Distribution",
        "correlation_target": "Correlation with Crop Yield",
        "feature_correlations": "Feature Correlations",
        # Crop Recommendation
        "enter_soil": "Enter soil properties to get crop recommendations:",
        "nitrogen": "Nitrogen (N) mg/kg",
        "phosphorus": "Phosphorus (P) mg/kg",
        "potassium": "Potassium (K) mg/kg",
        "ph_level": "pH Level",
        "ec": "EC (dS/m)",
        "organic_carbon": "Organic Carbon (%)",
        "get_recommendations": "Get Recommendations",
        "top_crops": "Top 5 Recommended Crops",
        "description": "Description",
        "optimal_requirements": "Optimal Requirements",
        "suitability_score": "Suitability Score (%)",
        # Weather
        "weather_settings": "Weather Settings",
        "season": "Season",
        "spring": "spring",
        "summer": "summer",
        "autumn": "autumn",
        "winter": "winter",
        "current_weather": "Current Weather Conditions",
        "temperature": "Temperature",
        "rainfall": "Rainfall",
        "humidity": "Humidity",
        "wind": "Wind",
        "uv_index": "UV Index",
        "weather_risk": "Weather Risk Level",
        "alerts_warnings": "Alerts & Warnings",
        "planting_advice": "Planting Advice",
        "irrigation_advice": "Irrigation Advice",
        "forecast": "7-Day Weather Forecast",
        "forecast_viz": "Forecast Visualization",
        "temp_forecast": "7-Day Temperature Forecast",
        "rain_forecast": "7-Day Rainfall Forecast",
        "humidity_forecast": "7-Day Humidity Forecast",
        "weather_trends": "Weather Trends Analysis",
        "temp_trend": "Temperature Trend",
        "rain_trend": "Rainfall Trend",
        "overall_assessment": "Overall Assessment",
        "day": "Day",
        "date": "Date",
        "temp_c": "Temp (°C)",
        "rain_mm": "Rain (mm)",
        "humidity_pct": "Humidity (%)",
        "wind_kmh": "Wind (km/h)",
        "risk": "Risk",
        "conditions": "Conditions",
        # Disease Warning
        "disease_warning": "Disease Warning",
        "disease_description": "Monitor disease risks based on weather and soil conditions",
        "disease_settings": "Disease Settings",
        "select_crop": "Select Crop",
        "weather_scenario": "Weather Scenario",
        "normal": "Normal",
        "humid": "Humid",
        "hot_humid": "Hot & Humid",
        "dry": "Dry",
        "cold_wet": "Cold & Wet",
        "current_conditions": "Current Weather Conditions",
        "disease_risk": "Disease Risk Level",
        "critical_alerts": "Critical Disease Alerts",
        "disease_risk_table": "Disease Risk Assessment",
        "preventive_recommendations": "Preventive Recommendations",
        "soil_health": "Soil Health Assessment",
        "disease_forecast": "7-Day Disease Risk Forecast",
        "disease_categories": "Disease Categories",
        "fungal": "Fungal Diseases",
        "bacterial": "Bacterial Diseases",
        "viral": "Viral Diseases",
        "soil_borne": "Soil-borne Diseases",
        "category": "Category",
        "risk_percent": "Risk %",
        "severity": "Severity",
        "symptoms": "Symptoms",
        "prevention": "Prevention",
        "treatment": "Treatment",
        "top_diseases": "Top Diseases",
        "risk_level": "Risk Level",
        "risk_assessment_based": "Risk assessment based on weather conditions and crop type",
        "no_disease_risks": "No significant disease risks detected",
        "no_recommendations": "No specific recommendations - conditions are favorable",
        "soil_health_good": "Soil health is good - no disease risks detected",
        "disease_forecast_desc": "7-day forecast of disease risks based on weather trends",
        "disease_categories_desc": "Understanding different types of crop diseases",
        "fungal_desc": "Fungal Diseases - Spread through spores in humid conditions",
        "bacterial_desc": "Bacterial Diseases - Spread through water and tools",
        "viral_desc": "Viral Diseases - Spread through insect vectors",
        "soil_borne_desc": "Soil-borne Diseases - Persist in soil for years",
        "temperature": "Temperature",
        "humidity": "Humidity",
        "rainfall": "Rainfall",
        "overall_risk": "Overall Risk",
        "date": "Date",
        "conditions": "Conditions",
        # Model Results
        "model_performance": "Model Performance Comparison",
        "r2_score": "R2 Score",
        "rmse": "RMSE",
        "mae": "MAE",
        "best_model": "Best Model",
        "feature_importance": "Feature Importance",
        "training_time": "Training Time (s)",
        # Fertilizer Advisory
        "soil_properties": "Soil Properties",
        "crop_field_info": "Crop & Field Info",
        "field_area": "Field Area (hectares)",
        "health_score": "Soil Health Score (0-100)",
        "growing_season": "Growing Season",
        "generate_recommendations": "Generate Fertilizer Recommendations",
        "recommended_fertilizers": "Recommended Fertilizers",
        "no_fert_needed": "No additional fertilizer needed - soil is well-balanced",
        "quantity": "Quantity",
        "cost_level": "Cost Level",
        "npk_content": "NPK Content",
        "total_nutrients_needed": "Total Nutrients Needed",
        "soil_health_tips": "Soil Health Tips",
        "crop_health_measures": "Crop Health Measures",
        "vegetable_predictions": "Vegetable Predictions",
        "total_vegetables": "Total Vegetables Available",
        "select_vegetables": "Select Vegetables to Analyze",
        "vegetable_recommendations": "Vegetable Recommendations",
        "comparison_of_vegetables": "Comparison of Selected Vegetables"
    },
    "hi": {
        "title": "कृषि भूमि भविष्यवाणी प्रणाली",
        "nav": "नेविगेशन",
        "go_to": "जाएं",
        "home": "होम",
        "data_explorer": "डेटा एक्सप्लोरर",
        "crop_recommendation": "फसल सुझाव",
        "crops_catalog": "फसलों की सूची",
        "fertilizer_advisory": "खाद सलाह",
        "weather_forecast": "मौसम पूर्वानुमान",
        "model_results": "मॉडल परिणाम",
        "about": "इस परियोजना के बारे में",
        "features": "विशेषताएं",
        "quick_stats": "त्वरित आंकड़े",
        "total_samples": "कुल नमूने",
        "features_label": "विशेषताएं",
        "ml_models": "एमएल मॉडल",
        "crops_supported": "समर्थित फसलें",
        "hint": "विभिन्न अनुभागों के बीच नेविगेट करने के लिए साइडबार का उपयोग करें",
        "language": "भाषा",
        "select_language": "भाषा चुनें",
        # Data Explorer
        "dataset_overview": "डेटा अवलोकन",
        "statistical_summary": "सांख्यिकीय सारांश",
        "visualizations": "दृश्यावलोकन",
        "select_feature": "दृश्यावलोकन के लिए विशेषता चुनें",
        "frequency": "आवृत्ति",
        "distribution": "वितरण",
        "correlation_target": "फसल उपज के साथ सहसंबंध",
        "feature_correlations": "विशेषता सहसंबंध",
        # Crop Recommendation
        "enter_soil": "फसल सुझाव प्राप्त करने के लिए मिट्टी के गुण दर्ज करें:",
        "nitrogen": "नाइट्रोजन (N) मिलीग्राम/किग्रा",
        "phosphorus": "फास्फोरस (P) मिलीग्राम/किग्रा",
        "potassium": "पोटेशियम (K) मिलीग्राम/किग्रा",
        "ph_level": "pH स्तर",
        "ec": "EC (dS/m)",
        "organic_carbon": "कार्बनिक कार्बन (%)",
        "get_recommendations": "सुझाव प्राप्त करें",
        "top_crops": "शीर्ष 5 अनुशंसित फसलें",
        "description": "विवरण",
        "optimal_requirements": "इष्टतम आवश्यकताएं",
        "suitability_score": "उपयुक्तता स्कोर (%)",
        # Weather
        "weather_settings": "मौसम सेटिंग",
        "season": "मौसम",
        "spring": "वसंत",
        "summer": "गर्मी",
        "autumn": "पतझड़",
        "winter": "सर्दी",
        "current_weather": "वर्तमान मौसम की स्थिति",
        "temperature": "तापमान",
        "rainfall": "वर्षा",
        "humidity": "आर्द्रता",
        "wind": "हवा",
        "uv_index": "UV सूचकांक",
        "weather_risk": "मौसम जोखिम स्तर",
        "alerts_warnings": "अलर्ट और चेतावनी",
        "planting_advice": "रोपण सलाह",
        "irrigation_advice": "सिंचाई सलाह",
        "forecast": "7-दिन का मौसम पूर्वानुमान",
        "forecast_viz": "पूर्वानुमान दृश्यावलोकन",
        "temp_forecast": "7-दिन का तापमान पूर्वानुमान",
        "rain_forecast": "7-दिन का वर्षा पूर्वानुमान",
        "humidity_forecast": "7-दिन का आर्द्रता पूर्वानुमान",
        "weather_trends": "मौसम रुझान विश्लेषण",
        "temp_trend": "तापमान रुझान",
        "rain_trend": "वर्षा रुझान",
        "overall_assessment": "समग्र मूल्यांकन",
        "day": "दिन",
        "date": "तारीख",
        "temp_c": "तापमान (°C)",
        "rain_mm": "वर्षा (मिमी)",
        "humidity_pct": "आर्द्रता (%)",
        "wind_kmh": "हवा (किमी/घंटा)",
        "risk": "जोखिम",
        "conditions": "स्थितियां",
        # Disease Warning
        "disease_warning": "रोग चेतावनी",
        "disease_settings": "रोग सेटिंग",
        "select_crop": "फसल चुनें",
        "weather_scenario": "मौसम परिदृश्य",
        "normal": "सामान्य",
        "humid": "आर्द्र",
        "hot_humid": "गर्म और आर्द्र",
        "dry": "शुष्क",
        "cold_wet": "ठंडा और गीला",
        "current_conditions": "वर्तमान मौसम की स्थिति",
        "disease_risk": "रोग जोखिम स्तर",
        "critical_alerts": "क्रिटिकल रोग अलर्ट",
        "disease_risk_table": "रोग जोखिम मूल्यांकन",
        "preventive_recommendations": "निवारक सुझाव",
        "soil_health": "मिट्टी स्वास्थ्य मूल्यांकन",
        "disease_forecast": "7-दिन का रोग जोखिम पूर्वानुमान",
        "disease_categories": "रोग श्रेणियां",
        "fungal": "कवक रोग",
        "bacterial": "जीवाणु रोग",
        "viral": "वायरल रोग",
        "soil_borne": "मिट्टी जनित रोग",
        "category": "श्रेणी",
        "risk_percent": "जोखिम %",
        "severity": "गंभीरता",
        "symptoms": "लक्षण",
        "prevention": "रोकथाम",
        "treatment": "उपचार",
        "top_diseases": "प्रमुख रोग",
        "risk_level": "जोखिम स्तर",
        "disease_description": "मौसम और मिट्टी की स्थिति के आधार पर रोग जोखिम की निगरानी करें",
        "risk_assessment_based": "मौसम की स्थिति और फसल के प्रकार के आधार पर जोखिम मूल्यांकन",
        "no_disease_risks": "कोई महत्वपूर्ण रोग जोखिम नहीं पाया गया",
        "no_recommendations": "कोई विशिष्ट सुझाव नहीं - स्थितियां अनुकूल हैं",
        "soil_health_good": "मिट्टी का स्वास्थ्य अच्छा है - कोई रोग जोखिम नहीं पाया गया",
        "disease_forecast_desc": "मौसम के रुझान के आधार पर 7 दिनों का रोग जोखिम पूर्वानुमान",
        "disease_categories_desc": "विभिन्न प्रकार की फसल रोगों को समझना",
        "fungal_desc": "कवक रोग - आर्द्र स्थितियों में बीजाणुओं के माध्यम से फैलते हैं",
        "bacterial_desc": "जीवाणु रोग - पानी और उपकरणों के माध्यम से फैलते हैं",
        "viral_desc": "वायरल रोग - कीट वाहकों के माध्यम से फैलते हैं",
        "soil_borne_desc": "मिट्टी जनित रोग - मिट्टी में वर्षों तक रहते हैं",
        "temperature": "तापमान",
        "humidity": "आर्द्रता",
        "rainfall": "वर्षा",
        "overall_risk": "कुल जोखिम",
        "date": "तारीख",
        "conditions": "स्थितियां",
        # Model Results
        "model_performance": "मॉडल प्रदर्शन तुलना",
        "r2_score": "R2 स्कोर",
        "rmse": "RMSE",
        "mae": "MAE",
        "best_model": "सर्वश्रेष्ठ मॉडल",
        "feature_importance": "विशेषता महत्व",
        "training_time": "प्रशिक्षण समय (सेकंड)",
        # Fertilizer Advisory
        "soil_properties": "मिट्टी के गुण",
        "crop_field_info": "फसल और खेत की जानकारी",
        "field_area": "खेत का क्षेत्र (हेक्टेयर)",
        "health_score": "मिट्टी स्वास्थ्य स्कोर (0-100)",
        "growing_season": "बढ़ते हुए मौसम",
        "generate_recommendations": "खाद सिफारिशें उत्पन्न करें",
        "recommended_fertilizers": "अनुशंसित खाद",
        "no_fert_needed": "अतिरिक्त खाद की आवश्यकता नहीं - मिट्टी संतुलित है",
        "quantity": "मात्रा",
        "cost_level": "लागत स्तर",
        "npk_content": "NPK सामग्री",
        "total_nutrients_needed": "आवश्यक कुल पोषक तत्व",
        "soil_health_tips": "मिट्टी स्वास्थ्य सुझाव",
        "crop_health_measures": "फसल स्वास्थ्य उपाय",
        "vegetable_predictions": "सब्जी भविष्यवाणी",
        "total_vegetables": "कुल उपलब्ध सब्जियां",
        "select_vegetables": "विश्लेषण के लिए सब्जियां चुनें",
        "vegetable_recommendations": "सब्जी की सिफारिशें",
        "comparison_of_vegetables": "चयनित सब्जियों की तुलना"
    }
}

def get_text(key, lang="en"):
    """Get translated text"""
    return TRANSLATIONS.get(lang, TRANSLATIONS["en"]).get(key, key)


# Page configuration
st.set_page_config(
    page_title="Soil Prediction System",
    page_icon="🌱",
    layout="wide"
)


def main():
    # Initialize session state for page index if not exists
    if 'page_index' not in st.session_state:
        st.session_state['page_index'] = 0
    
    # Language selector in sidebar
    st.sidebar.markdown("---")
    st.sidebar.header(get_text("language"))
    selected_lang = st.sidebar.selectbox(
        get_text("select_language"),
        options=list(LANGUAGES.keys()),
        index=0,
        key="lang_selector"
    )
    lang_code = LANGUAGES[selected_lang]
    
    # Title
    st.title("🌱 " + get_text("title", lang_code))
    st.markdown("---")
    
    # Sidebar - page options based on current language
    page_options = [get_text("home", lang_code), get_text("data_explorer", lang_code), 
                   get_text("crop_recommendation", lang_code), get_text("crops_catalog", lang_code),
                   "🍎 Fruit Predictions", "🥬 " + get_text("vegetable_predictions", lang_code),
                   get_text("fertilizer_advisory", lang_code),
                   get_text("weather_forecast", lang_code), get_text("disease_warning", lang_code), 
                   get_text("model_results", lang_code)]
    
    # Sidebar
    st.sidebar.header(get_text("nav"))
    page = st.sidebar.radio(
        get_text("go_to"),
        page_options,
        index=st.session_state['page_index'],
        key="nav_radio"
    )
    
    # Determine page index from selection
    page_idx = page_options.index(page) if page in page_options else 0
    st.session_state['page_index'] = page_idx
    
    # Route to appropriate page function
    if page_idx == 0:
        home_page(lang_code)
    elif page_idx == 1:
        data_explorer_page(lang_code)
    elif page_idx == 2:
        crop_recommendation_page(lang_code)
    elif page_idx == 3:
        crop_catalog_page(lang_code)
    elif page_idx == 4:
        fruit_predictions_page(lang_code)
    elif page_idx == 5:
        vegetable_predictions_page(lang_code)
    elif page_idx == 6:
        fertilizer_advisory_page(lang_code)
    elif page_idx == 7:
        weather_forecast_page(lang_code)
    elif page_idx == 8:
        disease_warning_page(lang_code)
    elif page_idx == 9:
        model_results_page(lang_code)


def home_page(lang="en",):
    """Home page with project overview"""
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header(get_text("about", lang))
        st.markdown("""
        This **Soil Prediction System** uses Machine Learning to:
        
        - **Predict soil properties** (pH, N, P, K levels)
        - **Recommend suitable crops** based on soil analysis
        - **Analyze soil data** with interactive visualizations
        
        ### Features
        - Multiple ML algorithms (Random Forest, XGBoost, Neural Networks)
        - Interactive crop recommendation engine
        - Comprehensive data visualization
        - Easy-to-use web dashboard
        """)
        
        st.info("💡 " + get_text("hint", lang))
    
    with col2:
        st.image("https://img.icons8.com/color/96/000000/wheat.png", width=100)
        st.markdown("### " + get_text("quick_stats", lang))
        
        # Generate sample stats
        st.metric(get_text("total_samples", lang), "2,000")
        st.metric(get_text("features_label", lang), "12")
        st.metric(get_text("ml_models", lang), "8")
        st.metric(get_text("crops_supported", lang), "30")


def data_explorer_page(lang="en"):
    """Data exploration page"""
    st.header("📊 " + get_text("data_explorer", lang))
    
    # Load data
    loader = SoilDataLoader()
    df = loader.generate_synthetic_data(1000)
    
    # Data overview
    st.subheader(get_text("dataset_overview", lang))
    st.dataframe(df.head(10), use_container_width=True)
    
    # Statistics
    st.subheader(get_text("statistical_summary", lang))
    st.dataframe(df.describe(), use_container_width=True)
    
    # Visualization options
    st.subheader(get_text("visualizations", lang))
    
    col1, col2 = st.columns(2)
    
    with col1:
        selected_feature = st.selectbox(
            get_text("select_feature", lang),
            df.select_dtypes(include=[np.number]).columns
        )
        
        # Histogram
        fig, ax = plt.subplots()
        ax.hist(df[selected_feature], bins=30, edgecolor='black', alpha=0.7)
        ax.set_xlabel(selected_feature)
        ax.set_ylabel(get_text("frequency", lang))
        ax.set_title(f'{selected_feature} {get_text("distribution", lang)}')
        st.pyplot(fig)
    
    with col2:
        # Correlation with target
        if 'crop_yield' in df.columns:
            corr = df.corr()['crop_yield'].drop('crop_yield').sort_values(ascending=False)
            
            fig, ax = plt.subplots(figsize=(8, 6))
            corr.plot(kind='barh', ax=ax, color=['green' if x > 0 else 'red' for x in corr])
            ax.set_xlabel(get_text("correlation_target", lang))
            ax.set_title(get_text("feature_correlations", lang))
            ax.axvline(x=0, color='black', linestyle='--', linewidth=0.5)
            st.pyplot(fig)


def crop_recommendation_page(lang="en"):
    """Crop recommendation page"""
    st.header("🌾 " + get_text("crop_recommendation", lang))
    st.markdown(get_text("enter_soil", lang))
    
    # Input fields
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        N = st.number_input(get_text("nitrogen", lang), min_value=0, max_value=500, value=250)
    with col2:
        P = st.number_input(get_text("phosphorus", lang), min_value=0, max_value=100, value=45)
    with col3:
        K = st.number_input(get_text("potassium", lang), min_value=0, max_value=500, value=200)
    with col4:
        pH = st.number_input(get_text("ph_level", lang), min_value=0.0, max_value=10.0, value=6.5, step=0.1)
    
    # Additional inputs
    col1, col2 = st.columns(2)
    with col1:
        EC = st.number_input(get_text("ec", lang), min_value=0.0, max_value=5.0, value=0.5, step=0.1)
    with col2:
        OC = st.number_input(get_text("organic_carbon", lang), min_value=0.0, max_value=5.0, value=1.2, step=0.1)
    
    # Get recommendations
    if st.button(get_text("get_recommendations", lang), type="primary"):
        soil_properties = {
            'N': N,
            'P': P,
            'K': K,
            'pH': pH,
            'EC': EC,
            'OC': OC
        }
        
        recommender = CropRecommender()
        recommendations = recommender.recommend(soil_properties, top_n=5)
        
        st.subheader(get_text("top_crops", lang))
        
        for i, rec in enumerate(recommendations, 1):
            with st.expander(f"{i}. {rec['crop']} - {rec['suitability_score']*100:.1f}%", expanded=True):
                st.markdown(f"**{get_text('description', lang)}:** {rec['description']}")
                
                req = rec['requirements']
                st.markdown("---")
                st.markdown(f"**{get_text('optimal_requirements', lang)}:**")
                st.markdown(f"- pH: {req['pH_min']} - {req['pH_max']}")
                st.markdown(f"- N: {req['N_min']} - {req['N_max']} mg/kg")
                st.markdown(f"- P: {req['P_min']} - {req['P_max']} mg/kg")
                st.markdown(f"- K: {req['K_min']} - {req['K_max']} mg/kg")
        
        # Visualization
        crops = [r['crop'] for r in recommendations]
        scores = [r['suitability_score'] * 100 for r in recommendations]
        
        fig, ax = plt.subplots(figsize=(10, 5))
        colors = plt.cm.RdYlGn(np.array(scores) / 100)
        bars = ax.barh(crops, scores, color=colors, edgecolor='black')
        ax.set_xlabel(get_text("suitability_score", lang))
        ax.set_xlim(0, 100)
        
        for bar, score in zip(bars, scores):
            ax.text(score + 1, bar.get_y() + bar.get_height()/2, 
                   f'{score:.1f}%', va='center')
        
        st.pyplot(fig)


def crop_catalog_page(lang="en"):
    """Display all 30 crops in catalog format"""
    st.header(f"🌾 {get_text('crops_catalog', lang)}")
    
    # Initialize recommender
    recommender = CropRecommender()
    all_crops = recommender.list_all_crops()
    
    st.subheader(f"📚 Total Crops Available: {len(all_crops)}")
    
    # Organize crops by category
    cereals = ['Rice', 'Wheat', 'Corn', 'Barley', 'Oat', 'Sorghum', 'Rye', 'Millet']
    legumes = ['Soybean', 'Chickpea', 'Peas', 'Beans', 'Lentils']
    oilseeds = ['Sunflower', 'Mustard', 'Groundnut']
    cash_crops = ['Cotton', 'Sugarcane']
    vegetables = ['Potato', 'Tomato', 'Onion', 'Garlic', 'Brinjal', 'Cabbage', 'Carrot', 'Cucumber', 'Lettuce', 'Spinach', 'Pepper']
    fruits = ['Banana', 'Mango', 'Apple', 'Orange', 'Grapes', 'Papaya', 'Pineapple', 'Guava', 'Lemon', 'Strawberry', 'Coconut', 'Pomegranate', 'Kiwi', 'Passion Fruit', 'Dragon Fruit', 'Blueberry', 'Peach', 'Watermelon', 'Plum', 'Cherry', 'Avocado', 'Fig']
    
    categories = {
        '🌾 Cereals & Grains': cereals,
        '🫘 Legumes & Pulses': legumes,
        '🌻 Oil Seeds': oilseeds,
        '💰 Cash Crops': cash_crops,
        '🥬 Vegetables': vegetables,
        '🍌 Fruits': fruits
    }
    
    # Create tabs for each category
    tabs = st.tabs([f"{cat} ({len(crops)})" for cat, crops in categories.items()])
    
    for tab, (category, crops) in zip(tabs, categories.items()):
        with tab:
            st.markdown(f"### {category}")
            
            # Get available crops in this category
            available = [c for c in crops if c in all_crops]
            
            # Display crops in columns
            cols_per_row = 2
            for i in range(0, len(available), cols_per_row):
                cols = st.columns(cols_per_row)
                for col_idx, crop in enumerate(available[i:i+cols_per_row]):
                    with cols[col_idx]:
                        details = recommender.get_crop_details(crop)
                        soil_reqs = recommender.get_soil_requirements(crop)
                        
                        with st.expander(f"🌱 {crop}", expanded=False):
                            st.markdown(f"**Description:** {details['description']}")
                            st.markdown("---")
                            st.markdown("**Soil Requirements:**")
                            st.markdown(f"- **Optimal pH:** {soil_reqs['optimal_pH']:.1f}")
                            st.markdown(f"- **pH Range:** {soil_reqs['pH_range']}")
                            st.markdown(f"- **Nitrogen:** {soil_reqs['N_range']}")
                            st.markdown(f"- **Phosphorus:** {soil_reqs['P_range']}")
                            st.markdown(f"- **Potassium:** {soil_reqs['K_range']}")
    
    # Summary statistics
    st.markdown("---")
    st.subheader("📊 Crop Database Summary")
    
    summary_cols = st.columns(6)
    for idx, (category, crops) in enumerate(categories.items()):
        available = [c for c in crops if c in all_crops]
        icon = category.split()[0]
        with summary_cols[idx]:
            st.metric(
                category.split('(')[0].strip().replace('🌾 ', '').replace('🫘 ', '').replace('🌻 ', '').replace('💰 ', '').replace('🥬 ', '').replace('🍌 ', ''),
                len(available),
                help=f"{category}"
            )


def fruit_predictions_page(lang="en"):
    """Display predictions and recommendations for all fruits based on soil conditions"""
    st.header("🍎 Fruit Predictions")
    
    # Initialize recommender
    recommender = CropRecommender()
    all_crops = recommender.list_all_crops()
    
    # Define all fruits
    all_fruits = ['Banana', 'Mango', 'Apple', 'Orange', 'Grapes', 'Papaya', 'Pineapple', 
                  'Guava', 'Lemon', 'Strawberry', 'Coconut', 'Pomegranate', 'Kiwi', 
                  'Passion Fruit', 'Dragon Fruit', 'Blueberry', 'Peach', 'Watermelon', 
                  'Plum', 'Cherry', 'Avocado', 'Fig']
    
    available_fruits = [f for f in all_fruits if f in all_crops]
    
    st.subheader(f"📊 Total Fruits Available: {len(available_fruits)}")
    
    # Create two columns for input and navigation
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("🌱 Enter Soil Properties")
        soil_pH = st.slider("pH Level", min_value=4.0, max_value=9.0, value=6.5, step=0.1)
        soil_N = st.number_input("Nitrogen (N) mg/kg", min_value=0, max_value=500, value=180)
        soil_P = st.number_input("Phosphorus (P) mg/kg", min_value=0, max_value=200, value=35)
        soil_K = st.number_input("Potassium (K) mg/kg", min_value=0, max_value=500, value=200)
        
        soil_properties = {
            'N': soil_N,
            'P': soil_P,
            'K': soil_K,
            'pH': soil_pH
        }
    
    with col2:
        st.subheader("🍎 Select Fruits to Analyze")
        selected_fruits = st.multiselect(
            "Choose fruits to display",
            available_fruits,
            default=available_fruits[:5]
        )
    
    st.markdown("---")
    
    if selected_fruits:
        # Display fruit predictions
        st.subheader(f"📋 Fruit Recommendations ({len(selected_fruits)} selected)")
        
        # Create tabs for each selected fruit
        tabs = st.tabs([f"🍎 {fruit}" for fruit in selected_fruits])
        
        for tab, fruit in zip(tabs, selected_fruits):
            with tab:
                details = recommender.get_crop_details(fruit)
                soil_reqs = recommender.get_soil_requirements(fruit)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### Description")
                    st.write(details['description'])
                    
                    st.markdown("### Soil Requirements")
                    st.markdown(f"- **Optimal pH:** {soil_reqs['optimal_pH']:.1f}")
                    st.markdown(f"- **pH Range:** {soil_reqs['pH_range']}")
                    st.markdown(f"- **Nitrogen:** {soil_reqs['N_range']}")
                    st.markdown(f"- **Phosphorus:** {soil_reqs['P_range']}")
                    st.markdown(f"- **Potassium:** {soil_reqs['K_range']}")
                
                with col2:
                    st.markdown("### Suitability Analysis")
                    
                    # Calculate suitability for this fruit
                    recs = recommender.recommend(soil_properties, top_n=22)
                    fruit_rec = next((r for r in recs if r['crop'] == fruit), None)
                    
                    if fruit_rec:
                        suitability = fruit_rec['suitability_score'] * 100
                        
                        # Color code based on suitability
                        if suitability >= 80:
                            color = "🟢"
                            status = "Excellent"
                        elif suitability >= 60:
                            color = "🟡"
                            status = "Good"
                        elif suitability >= 40:
                            color = "🟠"
                            status = "Fair"
                        else:
                            color = "🔴"
                            status = "Poor"
                        
                        st.metric(
                            f"{color} Suitability Score",
                            f"{suitability:.1f}%",
                            delta=status
                        )
                        
                        # Show compatibility details
                        st.markdown("**Compatibility Details:**")
                        st.markdown(f"- pH Level: {soil_pH} (Range: {soil_reqs['pH_range']})")
                        st.markdown(f"- Nitrogen: {soil_N} mg/kg (Range: {soil_reqs['N_range']})")
                        st.markdown(f"- Phosphorus: {soil_P} mg/kg (Range: {soil_reqs['P_range']})")
                        st.markdown(f"- Potassium: {soil_K} mg/kg (Range: {soil_reqs['K_range']})")
        
        st.markdown("---")
        
        # Summary comparison
        st.subheader("📊 Comparison of Selected Fruits")
        
        comparison_data = []
        for fruit in selected_fruits:
            recs = recommender.recommend(soil_properties, top_n=22)
            fruit_rec = next((r for r in recs if r['crop'] == fruit), None)
            
            if fruit_rec:
                comparison_data.append({
                    'Fruit': fruit,
                    'Suitability Score (%)': round(fruit_rec['suitability_score'] * 100, 1),
                    'Description': fruit_rec['description']
                })
        
        if comparison_data:
            df_comparison = pd.DataFrame(comparison_data)
            df_comparison = df_comparison.sort_values('Suitability Score (%)', ascending=False)
            
            st.dataframe(df_comparison, use_container_width=True)
            
            # Visualization
            fig, ax = plt.subplots(figsize=(12, 6))
            fruits_names = df_comparison['Fruit'].tolist()
            scores = df_comparison['Suitability Score (%)'].tolist()
            
            colors = ['#2ecc71' if s >= 80 else '#f39c12' if s >= 60 else '#e74c3c' for s in scores]
            ax.barh(fruits_names, scores, color=colors)
            ax.set_xlabel('Suitability Score (%)', fontsize=12)
            ax.set_title('Fruit Suitability Comparison', fontsize=14, fontweight='bold')
            ax.set_xlim(0, 100)
            
            for i, v in enumerate(scores):
                ax.text(v + 1, i, f'{v:.1f}%', va='center')
            
            st.pyplot(fig)
    else:
        st.info("📌 Please select at least one fruit to analyze")


def vegetable_predictions_page(lang="en"):
    """Display predictions and recommendations for all vegetables based on soil conditions"""
    st.header("🥬 " + get_text("vegetable_predictions", lang))
    
    # Initialize recommender
    recommender = CropRecommender()
    all_crops = recommender.list_all_crops()
    
    # Define all vegetables (25 total)
    all_vegetables = ['Potato', 'Tomato', 'Onion', 'Garlic', 'Brinjal', 'Cabbage', 
                      'Carrot', 'Cucumber', 'Lettuce', 'Spinach', 'Pepper', 'Radish',
                      'Cauliflower', 'Broccoli', 'Pumpkin', 'Okra', 'Green Beans', 
                      'Beetroot', 'Turnip', 'Bitter Gourd', 'Capsicum', 'Eggplant', 
                      'Zucchini', 'Kale', 'Celery']
    
    available_vegetables = [v for v in all_vegetables if v in all_crops]
    
    # Sidebar filter for season
    st.sidebar.markdown("---")
    st.sidebar.header("🌍 " + get_text("vegetable_predictions", lang))
    use_seasonal_filter = st.sidebar.checkbox("Filter by Weather Season", value=False)
    
    if use_seasonal_filter:
        selected_season = st.sidebar.selectbox(
            "Select Season",
            ["spring", "summer", "autumn", "winter"],
            format_func=lambda x: x.capitalize()
        )
        seasonal_vegetables = recommender.get_vegetables_by_season(selected_season)
        available_vegetables = [v for v in seasonal_vegetables if v in all_crops]
    
    st.subheader(f"📊 {get_text('total_vegetables', lang)}: {len(available_vegetables)}")
    
    # Create two columns for input and navigation
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("🌱 " + get_text("enter_soil", lang))
        soil_pH = st.slider(get_text("ph_level", lang), min_value=4.0, max_value=9.0, value=6.5, step=0.1)
        soil_N = st.number_input(get_text("nitrogen", lang), min_value=0, max_value=500, value=180)
        soil_P = st.number_input(get_text("phosphorus", lang), min_value=0, max_value=200, value=35)
        soil_K = st.number_input(get_text("potassium", lang), min_value=0, max_value=500, value=200)
        
        soil_properties = {
            'N': soil_N,
            'P': soil_P,
            'K': soil_K,
            'pH': soil_pH
        }
    
    with col2:
        st.subheader("🥬 " + get_text("select_vegetables", lang))
        selected_vegetables = st.multiselect(
            get_text("select_vegetables", lang),
            available_vegetables,
            default=available_vegetables[:5]
        )
    
    st.markdown("---")
    
    if selected_vegetables:
        # Display vegetable predictions
        st.subheader(f"📋 {get_text('vegetable_recommendations', lang)} ({len(selected_vegetables)} selected)")
        
        # Create tabs for each selected vegetable
        tabs = st.tabs([f"🥬 {vegetable}" for vegetable in selected_vegetables])
        
        for tab, vegetable in zip(tabs, selected_vegetables):
            with tab:
                details = recommender.get_crop_details(vegetable)
                soil_reqs = recommender.get_soil_requirements(vegetable)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### " + get_text("description", lang))
                    st.write(details['description'])
                    
                    st.markdown("### " + get_text("optimal_requirements", lang))
                    st.markdown(f"- **{get_text('optimal_ph', lang)}:** {soil_reqs['optimal_pH']:.1f}")
                    st.markdown(f"- **{get_text('ph_range', lang)}:** {soil_reqs['pH_range']}")
                    st.markdown(f"- **{get_text('nitrogen', lang)}:** {soil_reqs['N_range']}")
                    st.markdown(f"- **{get_text('phosphorus', lang)}:** {soil_reqs['P_range']}")
                    st.markdown(f"- **{get_text('potassium', lang)}:** {soil_reqs['K_range']}")
                
                with col2:
                    st.markdown("### " + get_text("suitability_score", lang))
                    
                    # Calculate suitability for this vegetable
                    recs = recommender.recommend(soil_properties, top_n=25)
                    veg_rec = next((r for r in recs if r['crop'] == vegetable), None)
                    
                    if veg_rec:
                        suitability = veg_rec['suitability_score'] * 100
                        
                        # Color code based on suitability
                        if suitability >= 80:
                            color = "🟢"
                            status = "Excellent"
                        elif suitability >= 60:
                            color = "🟡"
                            status = "Good"
                        elif suitability >= 40:
                            color = "🟠"
                            status = "Fair"
                        else:
                            color = "🔴"
                            status = "Poor"
                        
                        st.metric(
                            f"{color} " + get_text("suitability_score", lang),
                            f"{suitability:.1f}%",
                            delta=status
                        )
                        
                        # Show compatibility details
                        st.markdown("**" + get_text("optimal_requirements", lang) + ":**")
                        st.markdown(f"- {get_text('ph_level', lang)}: {soil_pH} ({soil_reqs['pH_range']})")
                        st.markdown(f"- {get_text('nitrogen', lang)}: {soil_N} mg/kg ({soil_reqs['N_range']})")
                        st.markdown(f"- {get_text('phosphorus', lang)}: {soil_P} mg/kg ({soil_reqs['P_range']})")
                        st.markdown(f"- {get_text('potassium', lang)}: {soil_K} mg/kg ({soil_reqs['K_range']})")
        
        st.markdown("---")
        
        # Summary comparison
        st.subheader("📊 " + get_text("comparison_of_vegetables", lang))
        
        comparison_data = []
        for vegetable in selected_vegetables:
            recs = recommender.recommend(soil_properties, top_n=25)
            veg_rec = next((r for r in recs if r['crop'] == vegetable), None)
            
            if veg_rec:
                comparison_data.append({
                    'Vegetable': vegetable,
                    'Suitability Score (%)': round(veg_rec['suitability_score'] * 100, 1),
                    'Description': veg_rec['description']
                })
        
        if comparison_data:
            df_comparison = pd.DataFrame(comparison_data)
            df_comparison = df_comparison.sort_values('Suitability Score (%)', ascending=False)
            
            st.dataframe(df_comparison, use_container_width=True)
            
            # Visualization
            fig, ax = plt.subplots(figsize=(12, 6))
            veg_names = df_comparison['Vegetable'].tolist()
            scores = df_comparison['Suitability Score (%)'].tolist()
            
            colors = ['#2ecc71' if s >= 80 else '#f39c12' if s >= 60 else '#e74c3c' for s in scores]
            ax.barh(veg_names, scores, color=colors)
            ax.set_xlabel('Suitability Score (%)', fontsize=12)
            ax.set_title('Vegetable Suitability Comparison', fontsize=14, fontweight='bold')
            ax.set_xlim(0, 100)
            
            for i, v in enumerate(scores):
                ax.text(v + 1, i, f'{v:.1f}%', va='center')
            
            st.pyplot(fig)
    else:
        st.info("📌 Please select at least one vegetable to analyze")
    
    # Seasonal recommendations
    st.markdown("---")
    st.subheader("🌍 Seasonal Vegetable Recommendations")
    
    seasons = ['spring', 'summer', 'autumn', 'winter']
    season_names = {'spring': '🌸 Spring (Mar-May)', 'summer': '☀️ Summer (Jun-Aug)', 
                   'autumn': '🍂 Autumn (Sep-Nov)', 'winter': '❄️ Winter (Dec-Feb)'}
    
    season_cols = st.columns(4)
    
    for col, season in zip(season_cols, seasons):
        with col:
            seasonal_vegs = recommender.get_vegetables_by_season(season)
            available_seasonal = [v for v in seasonal_vegs if v in all_crops]
            
            st.markdown(f"**{season_names[season]}**")
            st.info(f"📊 {len(available_seasonal)} vegetables")
            
            for veg in available_seasonal[:5]:  # Show top 5
                st.caption(f"• {veg}")
            
            if len(available_seasonal) > 5:
                st.caption(f"+ {len(available_seasonal) - 5} more")
    
    # Detailed seasonal analysis
    st.markdown("---")
    st.subheader("📊 Best Vegetables by Season")
    
    season_tabs = st.tabs([season_names[s] for s in seasons])
    
    for tab, season in zip(season_tabs, seasons):
        with tab:
            seasonal_vegs = recommender.get_vegetables_by_season(season)
            available_seasonal = [v for v in seasonal_vegs if v in all_crops]
            
            st.markdown(f"**Season Details:** {season.title()}")
            
            if available_seasonal:
                # Create columns for seasonal vegetables
                n_cols = min(3, len(available_seasonal))
                seasonal_cols = st.columns(n_cols)
                
                for idx, veg in enumerate(available_seasonal):
                    col = seasonal_cols[idx % n_cols]
                    with col:
                        details = recommender.get_crop_details(veg)
                        soil_reqs = recommender.get_soil_requirements(veg)
                        
                        with st.container(border=True):
                            st.markdown(f"**{veg}**")
                            st.caption(details['description'])
                            st.markdown(f"pH: {soil_reqs['pH_range']}")
            else:
                st.info("No vegetables available for this season in current data")


def fertilizer_advisory_page(lang="en"):
    """Fertilizer recommendation and crop health advisory page"""
    st.header(f"🌾 {get_text('fertilizer_advisory', lang)}")
    
    # Initialize advisor
    advisor = FertilizerAdvisor()
    
    # Get list of crops
    available_crops = list(advisor.crop_requirements.keys())
    
    # Create columns for input
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader(f"📋 {get_text('soil_properties', lang)}")
        soil_pH = st.slider(f"{get_text('ph_level', lang)}", min_value=4.0, max_value=9.0, value=6.5, step=0.1)
        soil_N = st.number_input(f"{get_text('nitrogen', lang)}", min_value=0, max_value=500, value=180)
        soil_P = st.number_input(f"{get_text('phosphorus', lang)}", min_value=0, max_value=200, value=35)
        soil_K = st.number_input(f"{get_text('potassium', lang)}", min_value=0, max_value=500, value=200)
    
    with col2:
        st.subheader(f"🌱 {get_text('crop_field_info', lang)}")
        selected_crop = st.selectbox(f"{get_text('select_crop', lang)}", available_crops)
        field_area = st.number_input(f"{get_text('field_area', lang)}", min_value=0.1, max_value=100.0, value=1.0, step=0.5)
        health_score = st.slider(f"{get_text('health_score', lang)}", min_value=0, max_value=100, value=75, step=5)
        season = st.selectbox(f"{get_text('growing_season', lang)}", ["kharif", "rabi", "zaid"])
    
    # Get recommendations
    if st.button(f"📊 {get_text('generate_recommendations', lang)}", type="primary"):
        soil_data = {
            'pH': soil_pH,
            'N': soil_N,
            'P': soil_P,
            'K': soil_K
        }
        
        recommendations = advisor.recommend(
            soil_data=soil_data,
            crop=selected_crop,
            field_area_hectares=field_area,
            health_score=health_score,
            season=season,
            lang=lang
        )
        
        # Display main recommendations
        st.success(f"✅ {get_text('recommended_fertilizers', lang)} - {selected_crop}")
        
        # Current soil status
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric(get_text('health_status', lang), recommendations['health_status'], 
                     f"{recommendations['health_score']:.0f}/100")
        with col2:
            st.metric(get_text('nitrogen', lang), f"{recommendations['current_nutrients']['N']:.1f} mg/kg")
        with col3:
            st.metric(get_text('phosphorus', lang), f"{recommendations['current_nutrients']['P']:.1f} mg/kg")
        with col4:
            st.metric(get_text('potassium', lang), f"{recommendations['current_nutrients']['K']:.1f} mg/kg")
        
        # Display critical warnings if any
        if recommendations['warnings']:
            st.error(f"⚠️ **{get_text('critical_alerts', lang)}**")
            for warning in recommendations['warnings']:
                st.warning(warning)
        
        # Tabs for different sections
        tab1, tab2, tab3, tab4 = st.tabs([f"💊 {get_text('soil_properties', lang)}", 
                                          f"📅 Schedule", 
                                          f"🌱 {get_text('soil_health_tips', lang)}", 
                                          f"🌾 {get_text('crop_health_measures', lang)}"])
        
        with tab1:
            st.subheader(f"{get_text('recommended_fertilizers', lang)}")
            
            if not recommendations['recommended_fertilizers']:
                st.info(f"✓ {get_text('no_fert_needed', lang)}")
            else:
                for i, fert in enumerate(recommendations['recommended_fertilizers'], 1):
                    col1, col2 = st.columns([2, 1])
                    with col1:
                        st.markdown(f"**{i}. {fert['fertilizer']}**")
                        st.text(f"{get_text('quantity', lang)}: {fert['quantity']} kg/hectare")
                        st.text(f"Application: {fert['application_type']}")
                        st.caption(f"{get_text('cost_level', lang)}: {fert['cost_level'].title()}")
                    with col2:
                        npk = fert['npk_content']
                        st.markdown(f"**{get_text('npk_content', lang)}:**")
                        st.text(f"N: {npk['N']}%\nP: {npk['P']}%\nK: {npk['K']}%")
                    st.divider()
            
            # Total nutrients needed
            st.subheader(get_text('total_nutrients_needed', lang))
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(get_text('nitrogen', lang), recommendations['total_nutrients_needed']['N_kg'])
            with col2:
                st.metric(get_text('phosphorus', lang), recommendations['total_nutrients_needed']['P_kg'])
            with col3:
                st.metric(get_text('potassium', lang), recommendations['total_nutrients_needed']['K_kg'])
        
        with tab2:
            st.subheader("Fertilizer Application Schedule")
            
            for i, schedule in enumerate(recommendations['application_schedule'], 1):
                with st.container(border=True):
                    st.markdown(f"**Stage {i}: {schedule['timing']}**")
                    st.info(schedule['application'])
        
        with tab3:
            st.subheader("Soil Health Improvement Tips")
            
            health_level = recommendations['health_status']
            if health_level == "Excellent":
                st.success("✅ Your soil is in excellent condition!")
            elif health_level == "Good":
                st.info("✓ Your soil health is good - maintain current practices")
            elif health_level == "Fair":
                st.warning("⚠️ Your soil health needs improvement")
            else:
                st.error("❌ Your soil health is poor - urgent action needed")
            
            for i, tip in enumerate(recommendations['soil_health_tips'], 1):
                st.markdown(f"**{i}. {tip}**")
        
        with tab4:
            st.subheader("Crop Health Maintenance Measures")
            
            measures = recommendations['crop_health_measures']
            
            # Group measures
            basic_measures = measures[:6]
            stress_measures = [m for m in measures if m not in basic_measures and not any(crop in m.lower() for crop in available_crops)]
            crop_specific = [m for m in measures if any(crop in m.lower() for crop in available_crops)]
            
            if health_score >= 70:
                st.success("**General Maintenance (Healthy Soil)**")
            else:
                st.warning("**Enhanced Maintenance (Poor Soil)**")
            
            for i, measure in enumerate(basic_measures, 1):
                st.markdown(f"**{i}. {measure}**")
            
            if stress_measures:
                st.warning("**Stress Reduction Measures**")
                for i, measure in enumerate(stress_measures, 1):
                    st.markdown(f"**{i}. {measure}**")
            
            if crop_specific:
                st.info("**Crop-Specific Care**")
                for measure in crop_specific:
                    st.markdown(f"• {measure}")
        
        # Download report
        st.divider()
        st.subheader("📄 Download Report")
        
        # Create report
        report = f"""
FERTILIZER & CROP HEALTH ADVISORY REPORT
{'='*60}

CROP: {selected_crop}
FIELD AREA: {field_area} hectare(s)
SEASON: {season}

SOIL HEALTH STATUS
{'-'*60}
Health Score: {recommendations['health_score']}/100 ({recommendations['health_status']})
pH: {recommendations['current_nutrients']['pH']}
Nitrogen: {recommendations['current_nutrients']['N']:.1f} mg/kg
Phosphorus: {recommendations['current_nutrients']['P']:.1f} mg/kg
Potassium: {recommendations['current_nutrients']['K']:.1f} mg/kg

NUTRIENT DEFICITS
{'-'*60}
N Deficit: {recommendations['nutrient_deficits']['N_deficit']} kg/hectare
P Deficit: {recommendations['nutrient_deficits']['P_deficit']} kg/hectare
K Deficit: {recommendations['nutrient_deficits']['K_deficit']} kg/hectare

RECOMMENDED FERTILIZERS
{'-'*60}
"""
        for i, fert in enumerate(recommendations['recommended_fertilizers'], 1):
            report += f"{i}. {fert['fertilizer']}: {fert['quantity']} kg/hectare\n"
        
        report += f"\nAPPLICATION SCHEDULE\n{'-'*60}\n"
        for i, schedule in enumerate(recommendations['application_schedule'], 1):
            report += f"{i}. [{schedule['timing']}] {schedule['application']}\n"
        
        report += f"\nSOIL HEALTH TIPS\n{'-'*60}\n"
        for tip in recommendations['soil_health_tips']:
            report += f"• {tip}\n"
        
        if recommendations['warnings']:
            report += f"\nCRITICAL ALERTS\n{'-'*60}\n"
            for warning in recommendations['warnings']:
                report += f"⚠️  {warning}\n"
        
        st.download_button(
            label="📥 Download as Text",
            data=report,
            file_name=f"fertilizer_report_{selected_crop}_{field_area}ha.txt",
            mime="text/plain"
        )


def weather_forecast_page(lang="en"):
    """Weather forecast and alerts page"""
    st.header("🌤️ " + get_text("weather_forecast", lang))
    st.markdown("Real-time weather monitoring and agricultural alerts")
    
    # Sidebar for weather settings
    st.sidebar.markdown("---")
    st.sidebar.header(get_text("weather_settings", lang))
    season = st.sidebar.selectbox(
        get_text("season", lang), 
        [get_text("spring", lang), get_text("summer", lang), get_text("autumn", lang), get_text("winter", lang)], 
        index=0
    )
    
    # Initialize weather systems
    weather_sim = WeatherSimulator(seed=42)
    weather_system = WeatherAlertSystem()
    
    # Generate current weather
    current_weather = weather_sim.generate_current_weather(season=season)
    weather_alerts = weather_system.get_weather_alerts(current_weather)
    
    # Current Weather Section
    st.subheader("📍 " + get_text("current_weather", lang))
    
    # Weather metrics in columns
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("🌡️ " + get_text("temperature", lang), f"{current_weather['temperature']}°C")
    with col2:
        st.metric("💧 " + get_text("rainfall", lang), f"{current_weather['rainfall']} mm")
    with col3:
        st.metric("💦 " + get_text("humidity", lang), f"{current_weather['humidity']}%")
    with col4:
        st.metric("🌬️ " + get_text("wind", lang), f"{current_weather['wind_speed']} km/h")
    with col5:
        st.metric("☀️ " + get_text("uv_index", lang), f"{current_weather['uv_index']}")
    
    # Risk Level Indicator
    risk = weather_alerts['risk_level']
    risk_colors = {'low': 'green', 'moderate': 'yellow', 'high': 'orange', 'critical': 'red'}
    
    st.subheader("⚠️ " + get_text("weather_risk", lang))
    col1, col2 = st.columns([1, 3])
    with col1:
        if risk == 'low':
            st.success(f"🟢 {risk.upper()}")
        elif risk == 'moderate':
            st.warning(f"🟡 {risk.upper()}")
        elif risk == 'high':
            st.warning(f"🟠 {risk.upper()}")
        else:
            st.error(f"🔴 {risk.upper()}")
    with col2:
        st.write(f"Overall assessment: {weather_alerts['weather_summary']['conditions']}")
    
    # Alerts and Warnings
    st.subheader("🚨 " + get_text("alerts_warnings", lang))
    
    if weather_alerts['alerts']:
        for alert in weather_alerts['alerts']:
            if alert['severity'] == 'critical':
                st.error(f"{alert['icon']} **{alert['type'].upper()}**: {alert['message']}")
            else:
                st.warning(f"{alert['icon']} **{alert['type'].upper()}**: {alert['message']}")
    
    if weather_alerts['warnings']:
        for warning in weather_alerts['warnings']:
            st.info(f"{warning['icon']} **{warning['type']}**: {warning['message']}")
    
    if not weather_alerts['alerts'] and not weather_alerts['warnings']:
        st.success("✅ No weather alerts at this time")
    
    # Recommendations
    st.subheader("💡 Agricultural Recommendations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**🌱 " + get_text("planting_advice", lang) + "**")
        st.info(weather_alerts['planting_advice'])
    
    with col2:
        st.markdown("**💧 " + get_text("irrigation_advice", lang) + "**")
        st.info(weather_alerts['irrigation_advice'])
    
    # 7-Day Forecast
    st.markdown("---")
    st.subheader("📅 " + get_text("forecast", lang))
    
    forecast = weather_sim.generate_forecast(days=7, season=season)
    forecast_alerts = weather_system.get_forecast_alerts(forecast)
    
    # Forecast table
    forecast_data = []
    for day, alert in zip(forecast, forecast_alerts['daily_summary']):
        forecast_data.append({
            'Day': f"Day {alert['day']}",
            'Date': day['date'],
            'Temp (°C)': day['temperature'],
            'Rain (mm)': day['rainfall'],
            'Humidity (%)': day['humidity'],
            'Wind (km/h)': day['wind_speed'],
            'UV': day['uv_index'],
            'Risk': alert['risk'].upper(),
            'Conditions': alert['summary']
        })
    
    forecast_df = pd.DataFrame(forecast_data)
    st.dataframe(forecast_df, use_container_width=True)
    
    # Forecast visualization
    st.subheader("📊 " + get_text("forecast_viz", lang))
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Temperature trend
        fig, ax = plt.subplots(figsize=(10, 4))
        days = range(1, 8)
        temps = [f['temperature'] for f in forecast]
        ax.plot(days, temps, 'o-', color='red', linewidth=2, markersize=8)
        ax.fill_between(days, temps, alpha=0.3, color='red')
        ax.set_xlabel('Day')
        ax.set_ylabel('Temperature (°C)')
        ax.set_title('7-Day Temperature Forecast')
        ax.set_xticks(days)
        st.pyplot(fig)
    
    with col2:
        # Rainfall trend
        fig, ax = plt.subplots(figsize=(10, 4))
        rains = [f['rainfall'] for f in forecast]
        colors = ['blue' if r > 0 else 'gray' for r in rains]
        ax.bar(days, rains, color=colors, alpha=0.7, edgecolor='black')
        ax.set_xlabel('Day')
        ax.set_ylabel('Rainfall (mm)')
        ax.set_title('7-Day Rainfall Forecast')
        ax.set_xticks(days)
        st.pyplot(fig)
    
    # Humidity trend
    fig, ax = plt.subplots(figsize=(10, 4))
    humidities = [f['humidity'] for f in forecast]
    ax.plot(days, humidities, 's-', color='cyan', linewidth=2, markersize=8)
    ax.fill_between(days, humidities, alpha=0.3, color='cyan')
    ax.set_xlabel('Day')
    ax.set_ylabel('Humidity (%)')
    ax.set_title('7-Day Humidity Forecast')
    ax.set_xticks(days)
    st.pyplot(fig)
    
    # Forecast Trends
    st.subheader("📈 " + get_text("weather_trends", lang))
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**" + get_text("temp_trend", lang) + ":**")
        trend = forecast_alerts['trends']['temperature_trend']
        if trend == 'warming':
            st.warning(f"↗️ {trend.title()} - Temperatures increasing")
        elif trend == 'cooling':
            st.warning(f"↘️ {trend.title()} - Temperatures decreasing")
        else:
            st.success(f"➡️ {trend.title()} - Stable temperatures")
    
    with col2:
        st.markdown("**" + get_text("rain_trend", lang) + ":**")
        rain_trend = forecast_alerts['trends']['rainfall_trend']
        total_rain = forecast_alerts['trends']['expected_rainfall']
        if rain_trend == 'dry':
            st.warning(f"🏜️ {rain_trend.title()} - Expected: {total_rain}mm")
        elif rain_trend == 'wet':
            st.warning(f"🌧️ {rain_trend.title()} - Expected: {total_rain}mm")
        else:
            st.success(f"💧 {rain_trend.title()} - Expected: {total_rain}mm")
    
    # Overall Assessment
    st.markdown("---")
    st.subheader("🎯 " + get_text("overall_assessment", lang))
    st.info(forecast_alerts['overall_assessment'])


def disease_warning_page(lang="en"):
    """Disease warning page for crop and soil protection"""
    st.header("🦠 " + get_text("disease_warning", lang))
    st.markdown(get_text("disease_description", lang))
    
    # Initialize systems
    disease_system = CropDiseaseWarningSystem()
    disease_sim = DiseaseAlertSimulator(seed=42)
    weather_sim = WeatherSimulator(seed=42)
    
    # Sidebar for disease settings
    st.sidebar.markdown("---")
    st.sidebar.header(get_text("disease_settings", lang))
    selected_crop = st.sidebar.selectbox(
        get_text("select_crop", lang),
        ["general", "tomato", "wheat", "rice", "corn", "potato", "cotton", "grapes"],
        index=0
    )
    weather_scenario = st.sidebar.selectbox(
        get_text("weather_scenario", lang),
        [get_text("normal", lang), get_text("humid", lang), get_text("hot_humid", lang), 
         get_text("dry", lang), get_text("cold_wet", lang)],
        index=1
    )
    
    # Generate weather data based on scenario
    weather_data = disease_sim.generate_weather_scenario(weather_scenario)
    
    # Assess disease risk
    disease_assessment = disease_system.assess_disease_risk(weather_data, crop_type=selected_crop)
    
    # Current Conditions Display
    st.subheader("🌡️ " + get_text("current_conditions", lang))
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(get_text("temperature", lang), f"{weather_data['temperature']}°C")
    with col2:
        st.metric(get_text("humidity", lang), f"{weather_data['humidity']}%")
    with col3:
        st.metric(get_text("rainfall", lang), f"{weather_data['rainfall']}mm")
    
    # Overall Disease Risk
    st.markdown("---")
    st.subheader("⚠️ " + get_text("disease_risk", lang))
    
    risk = disease_assessment['overall_risk']
    col1, col2 = st.columns([1, 3])
    with col1:
        if risk == 'low':
            st.success(f"🟢 {risk.upper()}")
        elif risk == 'moderate':
            st.warning(f"🟡 {risk.upper()}")
        elif risk == 'high':
            st.warning(f"🟠 {risk.upper()}")
        else:
            st.error(f"🔴 {risk.upper()}")
    with col2:
        st.write(get_text("risk_assessment_based", lang))
    
    # Critical Alerts
    if disease_assessment['critical_alerts']:
        st.subheader("🚨 " + get_text("critical_alerts", lang))
        for disease in disease_assessment['critical_alerts']:
            # Find disease info
            for d in disease_assessment['disease_risks']:
                if d['disease'] == disease:
                    with st.expander(f"🔴 {disease}", expanded=True):
                        st.error(f"**{get_text('category', lang)}:** {d['category'].upper()}")
                        st.error(f"**{get_text('risk_level', lang)}:** {d['risk_level']*100:.1f}%")
                        st.markdown(f"**{get_text('symptoms', lang)}:** {d['symptoms']}")
                        st.markdown(f"**{get_text('prevention', lang)}:** {d['prevention']}")
                        st.markdown(f"**{get_text('treatment', lang)}:** {d['treatment']}")
    
    # Disease Risk Table
    st.subheader("📋 " + get_text("disease_risk_table", lang))
    
    if disease_assessment['disease_risks']:
        disease_data = []
        for d in disease_assessment['disease_risks']:
            severity_emoji = "🔴" if d['severity'] == 'critical' else ("🟠" if d['risk_level'] > 0.6 else "🟡")
            disease_data.append({
                'Disease': d['disease'],
                'Category': d['category'],
                'Risk %': f"{d['risk_level']*100:.1f}",
                'Severity': f"{severity_emoji} {d['severity']}"
            })
        
        disease_df = pd.DataFrame(disease_data)
        st.dataframe(disease_df, use_container_width=True)
    else:
        st.success("✅ " + get_text("no_disease_risks", lang))
    
    # Recommendations
    st.subheader("💡 " + get_text("preventive_recommendations", lang))
    
    if disease_assessment['recommendations']:
        for i, rec in enumerate(disease_assessment['recommendations'], 1):
            st.markdown(f"{i}. {rec}")
    else:
        st.info(get_text("no_recommendations", lang))
    
    # Soil Health Diseases
    st.markdown("---")
    st.subheader("🌱 " + get_text("soil_health", lang))
    
    # Generate sample soil data
    soil_data = {
        'pH': 6.5,
        'moisture': weather_data['rainfall'],
        'temperature': weather_data['temperature']
    }
    
    soil_assessment = disease_system.get_soil_health_diseases(soil_data)
    
    if soil_assessment['soil_disease_risks']:
        for soil_risk in soil_assessment['soil_disease_risks']:
            if soil_risk['risk'] == 'high':
                st.warning(f"**{soil_risk['disease']}** - {soil_risk['cause']}")
                st.write(f"   {get_text('treatment', lang)}: {soil_risk['action']}")
            else:
                st.info(f"**{soil_risk['disease']}** - {soil_risk['cause']}")
                st.write(f"   {get_text('treatment', lang)}: {soil_risk['action']}")
    else:
        st.success("✅ " + get_text("soil_health_good", lang))
    
    # Disease Forecast
    st.markdown("---")
    st.subheader("📅 " + get_text("disease_forecast", lang))
    st.markdown(get_text("disease_forecast_desc", lang))
    
    # Generate forecast
    disease_forecast = disease_sim.get_disease_forecast(days=7)
    
    forecast_data = []
    for day in disease_forecast:
        risk_emoji = "🟢" if day['disease_risk'] == 'low' else ("🟡" if day['disease_risk'] == 'moderate' else ("🟠" if day['disease_risk'] == 'high' else "🔴"))
        forecast_data.append({
            get_text("date", lang): day['date'],
            get_text("risk_level", lang): f"{risk_emoji} {day['disease_risk'].upper()}",
            get_text("top_diseases", lang): ', '.join(day['top_diseases']) if day['top_diseases'] else 'None'
        })
    
    forecast_df = pd.DataFrame(forecast_data)
    st.dataframe(forecast_df, use_container_width=True)
    
    # Disease categories legend
    st.markdown("---")
    st.subheader("📖 " + get_text("disease_categories", lang))
    st.markdown(get_text("disease_categories_desc", lang))
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        **{get_text("fungal", lang)}**
        - Powdery Mildew, Rust, Blight, Root Rot
        - {get_text("fungal_desc", lang)}
        
        **{get_text("bacterial", lang)}**
        - Bacterial Blight, Bacterial Wilt
        - {get_text("bacterial_desc", lang)}
        """)
    with col2:
        st.markdown(f"""
        **{get_text("viral", lang)}**
        - Mosaic Virus, Leaf Curl
        - {get_text("viral_desc", lang)}
        
        **{get_text("soil_borne", lang)}**
        - Fusarium Wilt, Nematodes
        - {get_text("soil_borne_desc", lang)}
        """)


def model_results_page(lang="en"):
    """Model results page"""
    st.header("🤖 " + get_text("model_results", lang))
    
    # Sample results (in real app, load from saved files)
    results_data = {
        'Model': ['Random Forest', 'XGBoost', 'Gradient Boosting', 'LightGBM', 
                  'MLP Neural Network', 'SVR', 'Ridge Regression', 'Lasso Regression'],
        'R2 Score': [0.92, 0.91, 0.90, 0.89, 0.87, 0.85, 0.82, 0.80],
        'RMSE': [0.08, 0.09, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14],
        'MAE': [0.06, 0.07, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12]
    }
    
    results_df = pd.DataFrame(results_data)
    
    # Display results table
    st.subheader(get_text("model_performance", lang))
    st.dataframe(results_df, use_container_width=True)
    
    # Best model
    st.subheader("🏆 " + get_text("best_model", lang))
    best = results_df.loc[results_df['R2 Score'].idxmax()]
    st.success(f"**{best['Model']}** achieves the highest R² Score of **{best['R2 Score']:.2f}**")
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        # R2 Score comparison
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh(results_df['Model'], results_df['R2 Score'], color='steelblue')
        ax.set_xlabel('R² Score')
        ax.set_title('Model Comparison: R² Score')
        ax.set_xlim(0, 1)
        st.pyplot(fig)
    
    with col2:
        # RMSE comparison
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh(results_df['Model'], results_df['RMSE'], color='coral')
        ax.set_xlabel('RMSE')
        ax.set_title('Model Comparison: RMSE')
        st.pyplot(fig)
    
    # Feature importance
    st.subheader("📈 " + get_text("feature_importance", lang))
    importance_data = {
        'Feature': ['N', 'P', 'K', 'pH', 'OC', 'EC', 'S', 'Zn', 'Fe', 'Mn', 'Cu', 'B'],
        'Importance': [0.25, 0.20, 0.18, 0.15, 0.08, 0.05, 0.03, 0.02, 0.02, 0.01, 0.005, 0.005]
    }
    importance_df = pd.DataFrame(importance_data)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=importance_df, palette='viridis', ax=ax)
    ax.set_title('Feature Importance')
    st.pyplot(fig)


if __name__ == '__main__':
    main()