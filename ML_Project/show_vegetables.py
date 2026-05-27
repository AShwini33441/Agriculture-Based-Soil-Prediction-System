#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Display all vegetables added to the system with language preference"""

import sys
import os

# Fix encoding for Windows console to support Unicode
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

from src.models.recommender import CropRecommender

# ============================================
# Language Support / भाषा सहायता
# ============================================
LANGUAGES = {
    "1": "en",
    "2": "hi"
}

LANGUAGE_NAMES = {
    "1": "English",
    "2": "हिंदी (Hindi)"
}

# Translation dictionary
TRANSLATIONS = {
    "en": {
        "vegetable_database": "VEGETABLE DATABASE - ALL 11 VEGETABLES AVAILABLE",
        "crop_database_summary": "Crop Database Summary",
        "total_crops": "Total Crops",
        "total_vegetables": "Total Vegetables",
        "cereals": "Cereals",
        "legumes": "Legumes",
        "oil_seeds": "Oil Seeds",
        "cash_crops": "Cash Crops",
        "fruits": "Fruits",
        "detailed_vegetable_information": "DETAILED VEGETABLE INFORMATION",
        "description": "Description",
        "optimal_ph": "Optimal pH",
        "ph_range": "pH Range",
        "nitrogen": "Nitrogen",
        "phosphorus": "Phosphorus",
        "potassium": "Potassium",
        "vegetables_by_category": "VEGETABLES BY CATEGORY",
        "root_vegetables": "Root Vegetables",
        "leafy_vegetables": "Leafy Vegetables",
        "solanaceae_family": "Solanaceae Family",
        "brassica_family": "Brassica Family",
        "cucurbitaceae_family": "Cucurbitaceae Family",
        "new_vegetables_added": "NEW VEGETABLES ADDED",
        "potato_desc": "Staple root vegetable with high starch content",
        "tomato_desc": "Warm-season crop with high nutrient requirements",
        "onion_desc": "Bulb crop with wide soil tolerance",
        "garlic_desc": "Bulb crop with low temperature requirements",
        "brinjal_desc": "Heat-loving vegetable requiring well-drained soils",
        "cabbage_desc": "Cool-season brassica with high nitrogen needs",
        "carrot_desc": "Root vegetable preferring loose, well-drained soils",
        "cucumber_desc": "Vine crop with warm temperature preference",
        "lettuce_desc": "Cool-season leafy vegetable",
        "spinach_desc": "Nutrient-rich leafy green preferring cool climates",
        "pepper_desc": "Heat-loving solanaceae crop with moderate requirements",
    },
    "hi": {
        "vegetable_database": "सब्जी डेटाबेस - 11 सब्जियां उपलब्ध",
        "crop_database_summary": "फसल डेटाबेस सारांश",
        "total_crops": "कुल फसलें",
        "total_vegetables": "कुल सब्जियां",
        "cereals": "अनाज",
        "legumes": "दालें",
        "oil_seeds": "तेलहन",
        "cash_crops": "नकदी फसलें",
        "fruits": "फल",
        "detailed_vegetable_information": "विस्तृत सब्जी जानकारी",
        "description": "विवरण",
        "optimal_ph": "इष्टतम pH",
        "ph_range": "pH रेंज",
        "nitrogen": "नाइट्रोजन",
        "phosphorus": "फास्फोरस",
        "potassium": "पोटेशियम",
        "vegetables_by_category": "श्रेणी के अनुसार सब्जियां",
        "root_vegetables": "कंद सब्जियां",
        "leafy_vegetables": "पत्तेदार सब्जियां",
        "solanaceae_family": "नाइटशेड परिवार",
        "brassica_family": "ब्रैसिका परिवार",
        "cucurbitaceae_family": "लौकी परिवार",
        "new_vegetables_added": "नई सब्जियां जोड़ी गई",
        "potato_desc": "उच्च स्टार्च सामग्री के साथ मुख्य कंद सब्जी",
        "tomato_desc": "गर्म मौसम की फसल जिसमें उच्च पोषक तत्व की आवश्यकता होती है",
        "onion_desc": "व्यापक मिट्टी सहिष्णुता के साथ बल्ब फसल",
        "garlic_desc": "कम तापमान की आवश्यकता के साथ बल्ब फसल",
        "brinjal_desc": "गर्म पसंद सब्जी जिसमें अच्छी जल निकासी वाली मिट्टी की आवश्यकता होती है",
        "cabbage_desc": "ठंडे मौसम की ब्रैसिका उच्च नाइट्रोजन की आवश्यकता के साथ",
        "carrot_desc": "ढीली, अच्छी जल निकासी वाली मिट्टी पसंद करने वाली कंद सब्जी",
        "cucumber_desc": "गर्म तापमान पसंद के साथ बेल फसल",
        "lettuce_desc": "ठंडे मौसम की पत्तेदार सब्जी",
        "spinach_desc": "पोषक तत्वों से भरपूर पत्तेदार हरा सब्जी जो ठंडी जलवायु पसंद करता है",
        "pepper_desc": "गर्म पसंद सोलानेसी फसल मध्यम आवश्यकताओं के साथ",
    }
}


def get_text(key, lang_code="en"):
    """Get translated text"""
    return TRANSLATIONS.get(lang_code, TRANSLATIONS["en"]).get(key, key)


def main():
    print("\n" + "=" * 100)
    print(get_text("vegetable_database"))
    print("=" * 100)
    
    # Language selection
    print("\n" + get_text("crop_database_summary"))
    print("-" * 100)
    print("Available Languages:")
    for key, lang in LANGUAGE_NAMES.items():
        print(f"  {key}. {lang}")
    
    lang_choice = input("\nSelect language (1 or 2): ").strip()
    lang_code = LANGUAGES.get(lang_choice, "en")
    
    rec = CropRecommender()
    all_crops = rec.list_all_crops()
    
    # Display menu
    print("\n" + "=" * 100)
    print("🌱 VEGETABLE CLASSIFICATION OPTIONS")
    print("=" * 100)
    print("\n1. By Category (Root, Leafy, Solanaceae, etc.)")
    print("2. By Season (Spring, Summer, Autumn, Winter)")
    print("3. By Agricultural Season (Kharif, Rabi, Zaid)")
    
    choice = input("\nSelect option (1, 2, or 3): ").strip()
    
    if choice == "2":
        # Season-wise display
        print("\n" + "=" * 100)
        print("🌍 VEGETABLES BY WEATHER SEASON")
        print("=" * 100)
        
        seasons = ['spring', 'summer', 'autumn', 'winter']
        season_emojis = {'spring': '🌸', 'summer': '☀️', 'autumn': '🍂', 'winter': '❄️'}
        season_names = {'spring': 'Spring', 'summer': 'Summer', 'autumn': 'Autumn', 'winter': 'Winter'}
        
        for season in seasons:
            seasonal_vegs = rec.get_vegetables_by_season(season)
            available_vegs = [v for v in seasonal_vegs if v in all_crops]
            
            print(f"\n{season_emojis[season]} {season_names[season].upper()} ({len(available_vegs)} vegetables)")
            print("-" * 80)
            
            for i, veg in enumerate(available_vegs, 1):
                details = rec.get_crop_details(veg)
                soil_reqs = rec.get_soil_requirements(veg)
                
                print(f"\n  {i}. {veg}")
                print(f"     Description: {details['description']}")
                print(f"     Optimal pH: {soil_reqs['optimal_pH']:.1f}")
                print(f"     pH Range: {soil_reqs['pH_range']}")
                print(f"     Nitrogen: {soil_reqs['N_range']}")
                print(f"     Phosphorus: {soil_reqs['P_range']}")
                print(f"     Potassium: {soil_reqs['K_range']}")
        
        print("\n" + "=" * 100)
        print("📊 SEASONAL SUMMARY")
        print("=" * 100)
        for season in seasons:
            seasonal_vegs = rec.get_vegetables_by_season(season)
            available_vegs = [v for v in seasonal_vegs if v in all_crops]
            print(f"{season_emojis[season]} {season_names[season]}: {len(available_vegs)} vegetables")
    
    elif choice == "3":
        # Agricultural season display
        print("\n" + "=" * 100)
        print("🌾 VEGETABLES BY AGRICULTURAL SEASON")
        print("=" * 100)
        
        ag_seasons = ['kharif', 'rabi', 'zaid']
        ag_names = {'kharif': 'Kharif (June-October)', 'rabi': 'Rabi (October-March)', 'zaid': 'Zaid (March-June)'}
        
        for ag_season in ag_seasons:
            ag_crops = rec.get_vegetables_by_agricultural_season(ag_season)
            available_crops = [c for c in ag_crops if c in all_crops]
            
            print(f"\n{ag_names[ag_season]} ({len(available_crops)} crops)")
            print("-" * 80)
            
            for i, crop in enumerate(available_crops, 1):
                details = rec.get_crop_details(crop)
                soil_reqs = rec.get_soil_requirements(crop)
                
                print(f"\n  {i}. {crop}")
                print(f"     Description: {details,['description']}")
                print(f"     Optimal pH: {soil_reqs['optimal_pH']:.1f}")
                print(f"     pH Range: {soil_reqs['pH_range']}")
                print(f"     Nitrogen: {soil_reqs['N_range']}")
    
    else:
        # Category-wise display (original)
        print("\n" + "=" * 100)
        print(get_text("vegetable_database"))
        print("=" * 100)
        
        # Define vegetables by category (25 total vegetables now)
        root_vegetables = ['Potato', 'Onion', 'Garlic', 'Carrot', 'Radish', 'Beetroot', 'Turnip']
        leafy_vegetables = ['Cabbage', 'Lettuce', 'Spinach', 'Kale']
        solanaceae = ['Tomato', 'Brinjal', 'Pepper', 'Eggplant', 'Capsicum']
        brassicas = ['Cauliflower', 'Broccoli']
        cucurbitaceae = ['Cucumber', 'Pumpkin', 'Zucchini', 'Bitter Gourd']
        other_vegetables = ['Okra', 'Green Beans', 'Celery']
        
        vegetables_by_category = {
            get_text('root_vegetables', lang_code): root_vegetables,
            get_text('leafy_vegetables', lang_code): leafy_vegetables,
            get_text('solanaceae_family', lang_code): solanaceae,
            'Brassica Family': brassicas,
            get_text('cucurbitaceae_family', lang_code): cucurbitaceae,
            'Other Vegetables': other_vegetables
        }
        
        all_vegetables = root_vegetables + leafy_vegetables + solanaceae + brassicas + cucurbitaceae + other_vegetables
        
        print(f"\n{get_text('total_vegetables', lang_code)}: {len(all_vegetables)}\n")
        
        # Display vegetables by category
        for category, veg_list in vegetables_by_category.items():
            available = [v for v in veg_list if v in all_crops]
            print(f"\n{category}:")
            print("-" * 80)
            
            for i, veg in enumerate(available, 1):
                details = rec.get_crop_details(veg)
                soil_reqs = rec.get_soil_requirements(veg)
                
                print(f"\n  {i}. {veg}")
                print(f"     {get_text('description', lang_code)}: {details['description']}")
                print(f"     {get_text('optimal_ph', lang_code)}: {soil_reqs['optimal_pH']:.1f}")
                print(f"     {get_text('ph_range', lang_code)}: {soil_reqs['pH_range']}")
                print(f"     {get_text('nitrogen', lang_code)}: {soil_reqs['N_range']}")
                print(f"     {get_text('phosphorus', lang_code)}: {soil_reqs['P_range']}")
                print(f"     {get_text('potassium', lang_code)}: {soil_reqs['K_range']}")
    
    # Summary
    print("\n" + "=" * 100)
    print("📊 VEGETABLE SYSTEM OVERVIEW")
    print("=" * 100)
    
    print("""
✅ TOTAL 25 VEGETABLES AVAILABLE

ORGANIZATION:
1. By Category - 6 Groups (Root, Leafy, Solanaceae, Brassica, Cucurbitaceae, Other)
2. By Season - 4 Seasons (Spring, Summer, Autumn, Winter)
3. By Agricultural Season - 3 Seasons (Kharif, Rabi, Zaid)

SEASONS EXPLAINED:
🌸 Spring (Mar-May): Cool temperatures, ideal for root & leafy vegetables
☀️ Summer (Jun-Aug): Hot weather, suitable for vine & heat-loving crops
🍂 Autumn (Sep-Nov): Moderate temperatures, bulb & brassica crops
❄️ Winter (Dec-Feb): Cool season, maximum vegetable variety available

Languages: English & Hindi (हिंदी)
""")
    print("=" * 100 + "\n")


if __name__ == "__main__":
    main()
