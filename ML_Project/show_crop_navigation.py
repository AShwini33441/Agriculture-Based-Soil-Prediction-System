#!/usr/bin/env python
"""Display crop navigation options as they appear in the dashboard"""

from src.models.recommender import CropRecommender

print("\n" + "=" * 100)
print("CROPS CATALOG - AS DISPLAYED IN STREAMLIT DASHBOARD")
print("=" * 100)

recommender = CropRecommender()
all_crops = recommender.list_all_crops()

print(f"\n📚 Total Crops Available: {len(all_crops)}\n")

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

# Display each category with crops
for category, crops in categories.items():
    available = [c for c in crops if c in all_crops]
    print(f"\n{category} ({len(available)} crops)")
    print("-" * 80)
    
    # Display crops in rows
    for i, crop in enumerate(available, 1):
        details = recommender.get_crop_details(crop)
        soil_reqs = recommender.get_soil_requirements(crop)
        
        print(f"\n  {i}. {crop}")
        print(f"     Description: {details['description']}")
        print(f"     Optimal pH: {soil_reqs['optimal_pH']:.1f}")
        print(f"     pH Range: {soil_reqs['pH_range']}")
        print(f"     Nitrogen: {soil_reqs['N_range']}")
        print(f"     Phosphorus: {soil_reqs['P_range']}")
        print(f"     Potassium: {soil_reqs['K_range']}")

# Summary
print("\n" + "=" * 100)
print("📊 CROP DATABASE SUMMARY")
print("=" * 100)

print("\nCategory Statistics:")
print("-" * 80)
for category, crops in categories.items():
    available = [c for c in crops if c in all_crops]
    category_name = category.split('(')[0].strip().replace('🌾 ', '').replace('🫘 ', '').replace('🌻 ', '').replace('💰 ', '').replace('🥬 ', '').replace('🍌 ', '')
    print(f"{category_name:25} {len(available):3} crops")

print("\n" + "=" * 100)
print("✅ NAVIGATION STRUCTURE IN DASHBOARD")
print("=" * 100)
print("""
The dashboard now includes:
1. ✓ Home - Quick stats showing 30 crops supported
2. ✓ Data Explorer - Dataset analysis
3. ✓ Crop Recommendation - Get top 5 crops for your soil
4. ✓ Crops Catalog (NEW!) - Browse all 30 crops organized by category
5. ✓ Fertilizer Advisory - Get fertilizer recommendations
6. ✓ Weather Forecast - Weather-based recommendations
7. ✓ Disease Warning - Crop disease risk assessment
8. ✓ Model Results - ML model performance metrics

The Crops Catalog features:
- Organized into 6 categories with separate tabs
- Each crop has expandable details
- Shows soil pH range, nitrogen, phosphorus, potassium requirements
- Searchable and organized layout
- Complete crop information accessible from one page
""")
print("=" * 100 + "\n")
