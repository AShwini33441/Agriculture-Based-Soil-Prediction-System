#!/usr/bin/env python
"""Display all available crops and recommendations"""

from src.models.recommender import CropRecommender

print("=" * 70)
print("COMPLETE CROP DATABASE - ALL AVAILABLE CROPS")
print("=" * 70)

rec = CropRecommender()
all_crops = rec.list_all_crops()

print(f"\nTotal Available Crops: {len(all_crops)}\n")

# Organize by category
cereals = ['Rice', 'Wheat', 'Corn', 'Barley', 'Oat', 'Sorghum', 'Rye', 'Millet']
legumes = ['Soybean', 'Chickpea', 'Peas', 'Beans', 'Lentils']
oilseeds = ['Sunflower', 'Mustard', 'Groundnut']
cash_crops = ['Cotton', 'Sugarcane']
vegetables = ['Potato', 'Tomato', 'Onion', 'Garlic', 'Brinjal', 'Cabbage', 'Carrot', 'Cucumber', 'Lettuce', 'Spinach', 'Pepper']
fruits = ['Banana', 'Mango', 'Apple', 'Orange', 'Grapes', 'Papaya', 'Pineapple', 'Guava', 'Lemon', 'Strawberry', 'Coconut', 'Pomegranate', 'Kiwi', 'Passion Fruit', 'Dragon Fruit', 'Blueberry', 'Peach', 'Watermelon', 'Plum', 'Cherry', 'Avocado', 'Fig']

categories = {
    'Cereals & Grains': cereals,
    'Legumes & Pulses': legumes,
    'Oil Seeds': oilseeds,
    'Cash Crops': cash_crops,
    'Vegetables': vegetables,
    'Fruits': fruits
}

for category, crops in categories.items():
    available = [c for c in crops if c in all_crops]
    print(f"{category}:")
    print(f"  {', '.join(available)}")
    print()

print("=" * 70)
print("CROP RECOMMENDATIONS FOR DIFFERENT SOIL CONDITIONS")
print("=" * 70)

# Test different soil conditions
test_scenarios = [
    {
        'name': 'Acidic Soil (Low pH)',
        'soil': {'N': 150, 'P': 30, 'K': 150, 'pH': 5.5},
        'top_n': 8
    },
    {
        'name': 'Neutral Soil (Balanced)',
        'soil': {'N': 200, 'P': 40, 'K': 180, 'pH': 6.5},
        'top_n': 8
    },
    {
        'name': 'Alkaline Soil (High pH)',
        'soil': {'N': 180, 'P': 35, 'K': 160, 'pH': 7.5},
        'top_n': 8
    },
    {
        'name': 'High Nitrogen Soil',
        'soil': {'N': 350, 'P': 50, 'K': 200, 'pH': 6.5},
        'top_n': 8
    },
    {
        'name': 'Low Nutrient Soil (Poor Fertility)',
        'soil': {'N': 80, 'P': 15, 'K': 80, 'pH': 6.5},
        'top_n': 8
    }
]

for scenario in test_scenarios:
    print(f"\n{scenario['name']}:")
    print(f"  Soil Properties: N={scenario['soil']['N']}, P={scenario['soil']['P']}, "
          f"K={scenario['soil']['K']}, pH={scenario['soil']['pH']}")
    print(f"\n  Top {scenario['top_n']} Recommended Crops:")
    
    recs = rec.recommend(scenario['soil'], top_n=scenario['top_n'])
    for i, r in enumerate(recs, 1):
        score = r['suitability_score'] * 100
        crop = r['crop']
        desc = r['description']
        print(f"    {i:2d}. {crop:15s} ({score:5.1f}%) - {desc}")

print("\n" + "=" * 70)
