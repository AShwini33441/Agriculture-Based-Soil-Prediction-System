#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Test script to verify CropRecommender methods are accessible"""

from src.models.recommender import CropRecommender

# Initialize recommender
print("Initializing CropRecommender...")
recommender = CropRecommender()

# Check if method exists
print(f"Has get_vegetables_by_season method: {hasattr(recommender, 'get_vegetables_by_season')}")
print(f"Method type: {type(getattr(recommender, 'get_vegetables_by_season', None))}")

# Try to call the method
try:
    print("\nCalling get_vegetables_by_season('spring')...")
    result = recommender.get_vegetables_by_season('spring')
    print(f"✅ SUCCESS! Result: {result}")
except AttributeError as e:
    print(f"❌ AttributeError: {e}")
except Exception as e:
    print(f"❌ Exception: {type(e).__name__}: {e}")

# Check seasonal vegetables dict
print(f"\nHas seasonal_vegetables dict: {hasattr(recommender, 'seasonal_vegetables')}")
if hasattr(recommender, 'seasonal_vegetables'):
    print(f"Seasonal vegetables keys: {list(recommender.seasonal_vegetables.keys())}")

# Test other seasonal methods
try:
    print("\nTesting get_vegetables_by_agricultural_season('kharif')...")
    result = recommender.get_vegetables_by_agricultural_season('kharif')
    print(f"✅ SUCCESS! Result: {result}")
except Exception as e:
    print(f"❌ Exception: {type(e).__name__}: {e}")
