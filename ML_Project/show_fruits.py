#!/usr/bin/env python
"""Display all fruits added to the system with language preference"""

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
        "fruit_database": "FRUIT DATABASE - ALL 22 FRUITS AVAILABLE",
        "crop_database_summary": "Crop Database Summary",
        "total_crops": "Total Crops",
        "total_fruits": "Total Fruits",
        "vegetables": "Vegetables",
        "cereals": "Cereals",
        "legumes": "Legumes",
        "oil_seeds": "Oil Seeds",
        "cash_crops": "Cash Crops",
        "detailed_fruit_information": "DETAILED FRUIT INFORMATION",
        "description": "Description",
        "optimal_ph": "Optimal pH",
        "ph_range": "pH Range",
        "nitrogen": "Nitrogen",
        "phosphorus": "Phosphorus",
        "potassium": "Potassium",
        "fruits_by_category": "FRUITS BY CATEGORY",
        "tropical_fruits": "Tropical Fruits",
        "citrus_fruits": "Citrus Fruits",
        "berries_vine_fruits": "Berries & Vine Fruits",
        "tree_fruits": "Tree Fruits",
        "melons_gourds": "Melons & Gourds",
        "new_fruits_added": "NEW FRUITS ADDED",
        "mango_desc": "Tropical fruit with high nutrient requirements",
        "orange_desc": "Citrus fruit tolerating alkaline soils",
        "grapes_desc": "Well-drained soils with high potassium needs",
        "papaya_desc": "High-nutrient tropical fruit",
        "pineapple_desc": "Acidic soil preference with high water needs",
        "guava_desc": "Hardy tropical fruit with wide pH tolerance",
        "lemon_desc": "Citrus fruit with wide pH tolerance",
        "strawberry_desc": "Berry crop with neutral soil preference",
        "coconut_desc": "Tropical fruit with high nutrient needs",
        "pomegranate_desc": "Drought-tolerant with wide pH range",
        "kiwi_desc": "Vine fruit with moderate soil requirements",
        "passion_fruit_desc": "Tropical vine with acidic soil preference",
        "dragon_fruit_desc": "Exotic tropical cactus fruit with dry soil tolerance",
        "blueberry_desc": "Acidic-loving berry crop with high antioxidants",
        "peach_desc": "Stone fruit with moderate chilling requirements",
        "watermelon_desc": "Warm-season melon with high water needs",
        "plum_desc": "Stone fruit with medium-depth soil requirements",
        "cherry_desc": "Stone fruit with well-drained soil preference",
        "avocado_desc": "Subtropical fruit with low pest tolerance to water stress",
        "fig_desc": "Drought-tolerant fruit with wide pH and soil tolerance",
        "banana_desc": "Popular tropical fruit with moderate nutrient requirements",
        "apple_desc": "Temperate tree fruit with cool climate requirements",
        "select_language": "Select Language",
    },
    "hi": {
        "fruit_database": "फल डेटाबेस - 22 उपलब्ध फल",
        "crop_database_summary": "फसल डेटाबेस सारांश",
        "total_crops": "कुल फसलें",
        "total_fruits": "कुल फल",
        "vegetables": "सब्जियां",
        "cereals": "अनाज",
        "legumes": "दालें",
        "oil_seeds": "तिलहन",
        "cash_crops": "नकदी फसलें",
        "detailed_fruit_information": "विस्तृत फल की जानकारी",
        "description": "विवरण",
        "optimal_ph": "इष्टतम pH",
        "ph_range": "pH रेंज",
        "nitrogen": "नाइट्रोजन",
        "phosphorus": "फास्फोरस",
        "potassium": "पोटेशियम",
        "fruits_by_category": "श्रेणी के अनुसार फल",
        "tropical_fruits": "उष्णकटिबंधीय फल",
        "citrus_fruits": "साइट्रस फल",
        "berries_vine_fruits": "बेरी और दाखलता फल",
        "tree_fruits": "पेड़ के फल",
        "melons_gourds": "खरबूजे और लौकी",
        "new_fruits_added": "नए फल जोड़े गए",
        "mango_desc": "उच्च पोषक आवश्यकताओं वाला उष्णकटिबंधीय फल",
        "orange_desc": "क्षारीय मिट्टी को सहन करने वाला साइट्रस फल",
        "grapes_desc": "अच्छी तरह से सूखा मिट्टी और उच्च पोटेशियम की आवश्यकता",
        "papaya_desc": "उच्च-पोषक उष्णकटिबंधीय फल",
        "pineapple_desc": "अम्लीय मिट्टी की पसंद और उच्च जल आवश्यकता",
        "guava_desc": "व्यापक pH सहिष्णुता के साथ कठोर उष्णकटिबंधीय फल",
        "lemon_desc": "व्यापक pH सहिष्णुता के साथ साइट्रस फल",
        "strawberry_desc": "तटस्थ मिट्टी की पसंद वाली बेरी फसल",
        "coconut_desc": "उच्च पोषक आवश्यकताओं वाला उष्णकटिबंधीय फल",
        "pomegranate_desc": "सूखा-सहिष्णु व्यापक pH रेंज के साथ",
        "kiwi_desc": "मध्यम मिट्टी की आवश्यकताओं के साथ दाखलता फल",
        "passion_fruit_desc": "अम्लीय मिट्टी की पसंद के साथ उष्णकटिबंधीय दाखलता",
        "dragon_fruit_desc": "सूखी मिट्टी सहिष्णुता के साथ विदेशी उष्णकटिबंधीय कैक्टस फल",
        "blueberry_desc": "अम्लीय-प्रेमी बेरी फसल उच्च एंटीऑक्सीडेंट के साथ",
        "peach_desc": "मध्यम ठंडी आवश्यकताओं के साथ पत्थर फल",
        "watermelon_desc": "गर्म मौसम का खरबूजा उच्च जल आवश्यकता के साथ",
        "plum_desc": "मध्यम-गहराई मिट्टी की आवश्यकताओं के साथ पत्थर फल",
        "cherry_desc": "अच्छी तरह से सूखी मिट्टी की पसंद के साथ पत्थर फल",
        "avocado_desc": "कम कीट सहिष्णुता के साथ उप-उष्णकटिबंधीय फल जल तनाव के लिए",
        "fig_desc": "व्यापक pH और मिट्टी सहिष्णुता के साथ सूखा-सहिष्णु फल",
        "banana_desc": "मध्यम पोषक आवश्यकताओं के साथ लोकप्रिय उष्णकटिबंधीय फल",
        "apple_desc": "ठंडी जलवायु की आवश्यकताओं के साथ समशीतोष्ण पेड़ का फल",
        "select_language": "भाषा चुनें",
    }
}

def get_text(key, lang="en"):
    """Get translated text"""
    return TRANSLATIONS.get(lang, TRANSLATIONS["en"]).get(key, key)

# Language selection
print("\n" + "=" * 100)
print("🌐 LANGUAGE SELECTION / भाषा चयन")
print("=" * 100)
print("\n1. English")
print("2. हिंदी (Hindi)")
print()

choice = input("Enter your choice (1 or 2): ").strip()
lang_code = LANGUAGES.get(choice, "en")

print("\n" + "=" * 100)
print("🍌 " + get_text("fruit_database", lang_code))
print("=" * 100)

recommender = CropRecommender()
all_crops = recommender.list_all_crops()

# Filter fruits
fruits = ['Banana', 'Apple', 'Mango', 'Orange', 'Grapes', 'Papaya', 'Pineapple', 'Guava', 'Lemon', 'Strawberry', 'Coconut', 'Pomegranate', 'Kiwi', 'Passion Fruit', 'Dragon Fruit', 'Blueberry', 'Peach', 'Watermelon', 'Plum', 'Cherry', 'Avocado', 'Fig']
available_fruits = [f for f in fruits if f in all_crops]

print(f"\n🌾 {get_text('crop_database_summary', lang_code)}:")
print(f"  {get_text('total_crops', lang_code)}: {len(all_crops)}")
print(f"  {get_text('total_fruits', lang_code)}: {len(available_fruits)}")
print(f"  {get_text('vegetables', lang_code)}: ~11")
print(f"  {get_text('cereals', lang_code)}: 8")
print(f"  {get_text('legumes', lang_code)}: 5")
print(f"  {get_text('oil_seeds', lang_code)}: 3")
print(f"  {get_text('cash_crops', lang_code)}: 2")

print("\n" + "=" * 100)
print("🍎 " + get_text("detailed_fruit_information", lang_code))
print("=" * 100)

for i, fruit in enumerate(available_fruits, 1):
    details = recommender.get_crop_details(fruit)
    soil_reqs = recommender.get_soil_requirements(fruit)
    
    print(f"\n{i:2d}. {fruit}")
    print(f"    {get_text('description', lang_code)}: {details['description']}")
    print(f"    {get_text('optimal_ph', lang_code)}:  {soil_reqs['optimal_pH']:.1f}")
    print(f"    {get_text('ph_range', lang_code)}:    {soil_reqs['pH_range']}")
    print(f"    {get_text('nitrogen', lang_code)}:    {soil_reqs['N_range']}")
    print(f"    {get_text('phosphorus', lang_code)}:  {soil_reqs['P_range']}")
    print(f"    {get_text('potassium', lang_code)}:   {soil_reqs['K_range']}")

print("\n" + "=" * 100)
print("📊 " + get_text("fruits_by_category", lang_code))
print("=" * 100)

categories = {
    f'🌴 {get_text("tropical_fruits", lang_code)}': ['Banana', 'Mango', 'Papaya', 'Pineapple', 'Coconut', 'Passion Fruit', 'Dragon Fruit', 'Avocado'],
    f'🍊 {get_text("citrus_fruits", lang_code)}': ['Orange', 'Lemon'],
    f'🍇 {get_text("berries_vine_fruits", lang_code)}': ['Grapes', 'Strawberry', 'Blueberry', 'Kiwi'],
    f'🍎 {get_text("tree_fruits", lang_code)}': ['Apple', 'Guava', 'Pomegranate', 'Peach', 'Plum', 'Cherry', 'Fig'],
    f'🍉 {get_text("melons_gourds", lang_code)}': ['Watermelon']
}

for category, fruits_list in categories.items():
    available = [f for f in fruits_list if f in all_crops]
    print(f"\n{category} ({len(available)})")
    print(f"  {', '.join(available)}")

print("\n" + "=" * 100)
print(f"✨ {get_text('new_fruits_added', lang_code)}:")
print(f"  🥭 Mango - {get_text('mango_desc', lang_code)}")
print(f"  🍊 Orange - {get_text('orange_desc', lang_code)}")
print(f"  🍇 Grapes - {get_text('grapes_desc', lang_code)}")
print(f"  🍈 Papaya - {get_text('papaya_desc', lang_code)}")
print(f"  🍍 Pineapple - {get_text('pineapple_desc', lang_code)}")
print(f"  🌴 Guava - {get_text('guava_desc', lang_code)}")
print(f"  🍋 Lemon - {get_text('lemon_desc', lang_code)}")
print(f"  🍓 Strawberry - {get_text('strawberry_desc', lang_code)}")
print(f"  🥥 Coconut - {get_text('coconut_desc', lang_code)}")
print(f"  🥜 Pomegranate - {get_text('pomegranate_desc', lang_code)}")
print(f"  🥝 Kiwi - {get_text('kiwi_desc', lang_code)}")
print(f"  💜 Passion Fruit - {get_text('passion_fruit_desc', lang_code)}")
print(f"  🐉 Dragon Fruit - {get_text('dragon_fruit_desc', lang_code)}")
print(f"  🫐 Blueberry - {get_text('blueberry_desc', lang_code)}")
print(f"  🍑 Peach - {get_text('peach_desc', lang_code)}")
print(f"  🍉 Watermelon - {get_text('watermelon_desc', lang_code)}")
print(f"  🍆 Plum - {get_text('plum_desc', lang_code)}")
print(f"  🍒 Cherry - {get_text('cherry_desc', lang_code)}")
print(f"  🫒 Avocado - {get_text('avocado_desc', lang_code)}")
print(f"  🪴 Fig - {get_text('fig_desc', lang_code)}")
print(f"  🍌 Banana - {get_text('banana_desc', lang_code)}")
print(f"  🍎 Apple - {get_text('apple_desc', lang_code)}")
print("=" * 100 + "\n")
