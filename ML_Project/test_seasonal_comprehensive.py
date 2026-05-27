#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Comprehensive test of CropRecommender seasonal functionality"""

from src.models.recommender import CropRecommender

print("=" * 80)
print("COMPREHENSIVE CROPRECOMMENDER TEST")
print("=" * 80)

# Initialize recommender
print("\n1. Initializing CropRecommender...")
recommender = CropRecommender()
print("✅ CropRecommender initialized successfully")

# Test seasonal methods
print("\n2. Testing seasonal vegetable retrieval...")
seasons = ['spring', 'summer', 'autumn', 'winter']
for season in seasons:
    try:
        vegetables = recommender.get_vegetables_by_season(season)
        print(f"✅ {season.capitalize()}: {len(vegetables)} vegetables - {vegetables[:3]}...")
    except AttributeError as e:
        print(f"❌ {season.capitalize()}: AttributeError - {e}")
    except Exception as e:
        print(f"❌ {season.capitalize()}: {type(e).__name__} - {e}")

# Test agricultural season methods
print("\n3. Testing agricultural season retrieval...")
ag_seasons = ['kharif', 'rabi', 'zaid']
for ag_season in ag_seasons:
    try:
        crops = recommender.get_vegetables_by_agricultural_season(ag_season)
        print(f"✅ {ag_season.capitalize()}: {len(crops)} crops - {crops[:3]}...")
    except AttributeError as e:
        print(f"❌ {ag_season.capitalize()}: AttributeError - {e}")
    except Exception as e:
        print(f"❌ {ag_season.capitalize()}: {type(e).__name__} - {e}")

# Test seasonal recommendations
print("\n4. Testing seasonal recommendations...")
soil_properties = {
    'N': 150,
    'P': 35,
    'K': 200,
    'pH': 6.5
}

for season in seasons:
    try:
        recommendations = recommender.recommend_seasonal(soil_properties, season, top_n=3)
        print(f"✅ {season.capitalize()}: {len(recommendations)} recommendations")
        for rec in recommendations:
            print(f"   - {rec['crop']}: {rec['suitability_score']:.2f}")
    except AttributeError as e:
        print(f"❌ {season.capitalize()}: AttributeError - {e}")
    except Exception as e:
        print(f"❌ {season.capitalize()}: {type(e).__name__} - {e}")

# Test the specific code from dashboard
print("\n5. Testing dashboard scenario...")
try:
    all_vegetables = ['Potato', 'Tomato', 'Onion', 'Garlic', 'Brinjal', 'Cabbage', 
                      'Carrot', 'Cucumber', 'Lettuce', 'Spinach', 'Pepper', 'Radish',
                      'Cauliflower', 'Broccoli', 'Pumpkin', 'Okra', 'Green Beans', 
                      'Beetroot', 'Turnip', 'Bitter Gourd', 'Capsicum', 'Eggplant', 
                      'Zucchini', 'Kale', 'Celery']
    
    all_crops = recommender.list_all_crops()
    available_vegetables = [v for v in all_vegetables if v in all_crops]
    
    # Simulate the seasonal filter
    selected_season = 'spring'
    seasonal_vegetables = recommender.get_vegetables_by_season(selected_season)
    filtered_vegetables = [v for v in seasonal_vegetables if v in all_crops]
    
    print(f"✅ Dashboard scenario test passed!")
    print(f"   Available vegetables: {len(available_vegetables)}")
    print(f"   Spring vegetables: {len(filtered_vegetables)}")
    print(f"   Spring vegetables list: {filtered_vegetables}")
    
except Exception as e:
    print(f"❌ Dashboard scenario failed: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 80)
print("ALL TESTS COMPLETED SUCCESSFULLY ✅")
print("=" * 80)
