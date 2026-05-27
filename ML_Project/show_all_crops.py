#!/usr/bin/env python
"""Display all 30 crops with detailed information"""

from src.models.recommender import CropRecommender

rec = CropRecommender()
all_crops = rec.list_all_crops()

print("\n" + "=" * 100)
print("COMPLETE CROP DATABASE - ALL 30 CROPS WITH DETAILS")
print("=" * 100)

print(f"\nTotal Crops Available: {len(all_crops)}\n")

# Display each crop with details
for i, crop in enumerate(all_crops, 1):
    details = rec.get_crop_details(crop)
    soil_reqs = rec.get_soil_requirements(crop)
    
    print(f"{i:2d}. {crop:15s}")
    print(f"    Description: {details['description']}")
    print(f"    Optimal pH:  {soil_reqs['optimal_pH']:.1f}")
    print(f"    pH Range:    {soil_reqs['pH_range']}")
    print(f"    N Range:     {soil_reqs['N_range']}")
    print(f"    P Range:     {soil_reqs['P_range']}")
    print(f"    K Range:     {soil_reqs['K_range']}")
    print()

print("=" * 100)
print("\n📋 CROP SUMMARY BY CATEGORY\n")

# Organize by category
cereals = ['Rice', 'Wheat', 'Corn', 'Barley', 'Oat', 'Sorghum', 'Rye', 'Millet']
legumes = ['Soybean', 'Chickpea', 'Peas', 'Beans', 'Lentils']
oilseeds = ['Sunflower', 'Mustard', 'Groundnut']
cash_crops = ['Cotton', 'Sugarcane']
vegetables = ['Potato', 'Tomato', 'Onion', 'Garlic', 'Brinjal', 'Cabbage', 'Carrot', 'Cucumber', 'Lettuce', 'Spinach', 'Pepper']
fruits = ['Banana', 'Mango', 'Apple', 'Orange', 'Grapes', 'Papaya', 'Pineapple', 'Guava', 'Lemon', 'Strawberry', 'Coconut', 'Pomegranate', 'Kiwi', 'Passion Fruit', 'Dragon Fruit', 'Blueberry', 'Peach', 'Watermelon', 'Plum', 'Cherry', 'Avocado', 'Fig']

categories = {
    '🌾 Cereals & Grains (8)': cereals,
    '🫘 Legumes & Pulses (5)': legumes,
    '🌻 Oil Seeds (3)': oilseeds,
    '💰 Cash Crops (2)': cash_crops,
    '🥬 Vegetables (11)': vegetables,
    '🍌 Fruits (22)': fruits
}

for category, crops in categories.items():
    available = [c for c in crops if c in all_crops]
    print(f"{category}")
    print(f"  {', '.join(available)}\n")

print("=" * 100)
print("\n🍎 PREDICT SOIL FOR ALL FRUITS - UNIFIED REQUIREMENTS\n")

# Extract all fruits and calculate aggregate soil requirements
all_fruits = ['Banana', 'Mango', 'Apple', 'Orange', 'Grapes', 'Papaya', 'Pineapple', 
              'Guava', 'Lemon', 'Strawberry', 'Coconut', 'Pomegranate', 'Kiwi', 
              'Passion Fruit', 'Dragon Fruit', 'Blueberry', 'Peach', 'Watermelon', 
              'Plum', 'Cherry', 'Avocado', 'Fig']

available_fruits_list = [f for f in all_fruits if f in all_crops]

if available_fruits_list:
    print(f"Total Fruits Available: {len(available_fruits_list)}\n")
    
    # Collect all soil requirements
    all_reqs = []
    for fruit in available_fruits_list:
        reqs = rec.get_soil_requirements(fruit)
        all_reqs.append(reqs)
        print(f"  • {fruit}")
    
    print("\n" + "-" * 100)
    print("UNIFIED SOIL REQUIREMENTS FOR ALL FRUITS (Aggregate Analysis)")
    print("-" * 100)
    
    # Calculate aggregate requirements
    if all_reqs:
        from statistics import mean
        
        pH_mins = [r['optimal_pH'] - 0.5 for r in all_reqs]
        pH_maxs = [r['optimal_pH'] + 0.5 for r in all_reqs]
        N_values = [float(r['N_range'].split('-')[0]) for r in all_reqs if '-' in r['N_range']]
        P_values = [float(r['P_range'].split('-')[0]) for r in all_reqs if '-' in r['P_range']]
        K_values = [float(r['K_range'].split('-')[0]) for r in all_reqs if '-' in r['K_range']]
        
        avg_pH = mean([r['optimal_pH'] for r in all_reqs])
        min_pH = min(pH_mins)
        max_pH = max(pH_maxs)
        avg_N = mean(N_values) if N_values else 150
        avg_P = mean(P_values) if P_values else 45
        avg_K = mean(K_values) if K_values else 200
        
        print(f"\n📊 PREDICTED OPTIMAL SOIL CONDITIONS:")
        print(f"  Average pH Level:      {avg_pH:.1f}")
        print(f"  pH Range Compatible:   {min_pH:.1f} - {max_pH:.1f}")
        print(f"  Average Nitrogen (N):  {avg_N:.0f} mg/kg")
        print(f"  Average Phosphorus(P): {avg_P:.0f} mg/kg")
        print(f"  Average Potassium (K): {avg_K:.0f} mg/kg")
        
        print(f"\n💡 RECOMMENDATION:")
        if min_pH < 6.0:
            print(f"  ⚠️  Soil is ACIDIC - Consider adding lime to raise pH")
        elif max_pH > 7.5:
            print(f"  ⚠️  Soil is ALKALINE - Consider adding sulfur to lower pH")
        else:
            print(f"  ✅ Maintain NEUTRAL to SLIGHTLY ACIDIC soil (pH {min_pH:.1f}-{max_pH:.1f})")
        
        print(f"  ✅ Ensure adequate nitrogen levels around {avg_N:.0f} mg/kg")
        print(f"  ✅ Ensure adequate phosphorus levels around {avg_P:.0f} mg/kg")
        print(f"  ✅ Ensure adequate potassium levels around {avg_K:.0f} mg/kg")

print("\n" + "=" * 100)
