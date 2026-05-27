"""
Fertilizer Advisor Module
Provides fertilizer recommendations based on soil properties, crop type, and crop health
"""

from typing import Dict, List, Optional, Tuple
import numpy as np


class FertilizerAdvisor:
    """Recommend fertilizers and dosages based on soil and crop conditions"""
    
    def __init__(self):
        # Language translations
        self.translations = {
            'en': {
                'no_fert_needed': 'No additional fertilizer needed',
                'excellent': 'Excellent',
                'good': 'Good',
                'fair': 'Fair',
                'poor': 'Poor',
                'low': 'Low',
                'medium': 'Medium',
                'high': 'High',
                'liquid_solid': 'Liquid/Solid',
                'solid': 'Solid',
                'liquid': 'Liquid',
                'at_sowing': 'At sowing',
                'days_after_sowing': 'days after sowing',
                'days_after_planting': 'days after planting',
                'basal_fertilizer': 'Basal fertilizer',
                'top_dressing': 'Top-dressing',
                'compost': 'Compost',
                'tons_hectare': 'tons/hectare',
                'foliar_spray': 'Foliar spray',
                'micronutrients': 'Micronutrients',
                'before_planting': 'Before planting',
                'every_days': 'Every',
                'composted_manure': 'Composted manure',
                'split_application': 'Split application',
                'basal_npk': 'Basal NPK',
                'at_planting': 'At planting',
                'kg_hectare': 'kg/hectare',
                'excellent_health': 'Soil health is excellent - maintain current practices',
                'good_health': 'Soil health is good - implement soil conservation',
                'fair_health': 'Soil health needs improvement - urgent action required',
                'poor_health': 'Soil health is poor - immediate intervention needed',
                'balanced_npk': 'Use balanced NPK ratios to sustain fertility',
                'compost_mulch': 'Apply compost or organic mulch annually',
                'crop_rotation': 'Rotate crops to maintain soil structure',
                'organic_matter': 'Increase organic matter by 20% (compost/manure)',
                'cover_crop': 'Consider cover cropping during off-season',
                'monitor_ph': 'Monitor soil pH and adjust if needed',
                'compost_manure': 'Apply 10 tons/hectare compost or well-rotted manure',
                'microbial': 'Use microbial inoculants to restore soil microbiology',
                'conservation': 'Avoid tillage and practice conservation agriculture',
                'green_manure': 'Add green manure crops to improve nitrogen',
                'vermicompost': 'Apply 15 tons/hectare compost mixed with vermicompost',
                'remediation': 'Consider soil remediation treatments',
                'biofertilizers': 'Use bio-fertilizers and microbial consortia',
                'crop_intensity': 'Limit crop intensity for 1-2 seasons',
                'test_soil': 'Test soil regularly for heavy metals and contaminants',
                'monitor_pest': 'Monitor crop regularly for pest and disease symptoms',
                'plant_spacing': 'Maintain proper plant spacing for air circulation',
                'irrigate_moisture': 'Irrigate based on soil moisture (not schedule)',
                'foliar_nutrients': 'Apply foliar nutrients every 15-20 days',
                'ipm': 'Use integrated pest management (IPM) strategies',
                'scout_disease': 'Scout for early disease signs weekly',
                'reduce_density': 'Reduce plant density by 10-15% to reduce stress',
                'irrigation_frequency': 'Increase irrigation frequency by 20%',
                'growth_promoters': 'Apply growth promoters (amino acids, seaweed extract)',
                'bioprotectants': 'Use bioprotectants to prevent disease',
                'rice_disease': 'Check for leaf blast and stem borer; use pheromone traps',
                'wheat_disease': 'Monitor for Septoria and rust; apply fungicide if needed',
                'corn_disease': 'Watch for fall armyworm; use pheromone traps and Bt',
                'tomato_disease': 'Screen for early/late blight; ensure good air flow',
                'potato_disease': 'Scout for late blight; maintain strict irrigation schedule',
                'banana_disease': 'Prevent Panama wilt with resistant varieties and rotation',
                'critical_n': '⚠️ CRITICAL: Nitrogen extremely deficient - apply immediately',
                'warning_n': '⚠️ WARNING: Excessive nitrogen may cause lodging and disease',
                'critical_p': '⚠️ CRITICAL: Phosphorus deficient - affects root development',
                'warning_p': '⚠️ WARNING: Excess phosphorus may lock up micronutrients',
                'critical_k': '⚠️ CRITICAL: Potassium deficient - crop quality will suffer',
                'warning_k': '⚠️ WARNING: High potassium may cause nutrient imbalance',
                'critical_acidic': '⚠️ CRITICAL: Soil very acidic - add lime (2-3 tons/hectare)',
                'critical_alkaline': '⚠️ CRITICAL: Soil very alkaline - add sulfur or sulfuric acid',
                'warning_rice_ph': '⚠️ WARNING: pH {ph} is too high for rice - iron deficiency expected',
                'warning_potato_ph': '⚠️ WARNING: pH {ph} may increase scab incidence in potato',
                'raise': 'raise',
                'lower': 'lower',
                'none': 'none',
                'ph_optimal': 'pH is optimal',
                'tons_hectare_lime': 'tons/hectare of lime',
                'tons_hectare_sulfur': 'tons/hectare of sulfur',
                # Crop-specific disease measures (English)
                'rice_disease': 'Check for leaf blast and stem borer; use pheromone traps',
                'wheat_disease': 'Monitor for Septoria and rust; apply fungicide if needed',
                'corn_disease': 'Watch for fall armyworm; use pheromone traps and Bt',
                'tomato_disease': 'Screen for early/late blight; ensure good air flow',
                'potato_disease': 'Scout for late blight; maintain strict irrigation schedule',
                'banana_disease': 'Prevent Panama wilt with resistant varieties and rotation',
                'barley_disease': 'Monitor for leaf scald and stripe mosaic virus',
                'oats_disease': 'Watch for crown rust and stem rust; apply fungicide if needed',
                'sorghum_disease': 'Check for anthracnose and grain mold; maintain air circulation',
                'chickpea_disease': 'Scout for ascochyta blight and chickpea wilt',
                'moong_disease': 'Monitor for yellow mosaic virus and powdery mildew',
                'urad_disease': 'Watch for leaf crinkle disease and insect vectors',
                'arhar_disease': 'Prevent Fusarium wilt and sterility mosaic virus',
                'spinach_disease': 'Screen for downy mildew and leaf spot; ensure good air flow',
                'cabbage_disease': 'Monitor for black rot and clubroot; practice crop rotation',
                'cauliflower_disease': 'Watch for black rot and Alternaria leaf spot',
                'broccoli_disease': 'Scout for clubroot and damping off; maintain soil drainage',
                'bell_pepper_disease': 'Monitor for anthracnose and bacterial spot',
                'cucumber_disease': 'Screen for powdery mildew and downy mildew',
                'onion_disease': 'Watch for onion pink root and fusarium basal rot',
                'carrot_disease': 'Scout for carrot rust fly and leaf blight',
                'apple_disease': 'Monitor for scab and powdery mildew; prune affected branches',
                'mango_disease': 'Prevent anthracnose and powdery mildew; maintain tree health',
                'chili_disease': 'Watch for anthracnose and bacterial spot; ensure proper spacing',
                'turmeric_disease': 'Scout for leaf blotch and rhizome rot; manage soil moisture',
                'ginger_disease': 'Monitor for leaf blotch and rhizome rot; improve drainage',
            },
            'hi': {
                'no_fert_needed': 'कोई अतिरिक्त खाद की आवश्यकता नहीं',
                'excellent': 'उत्कृष्ट',
                'good': 'अच्छा',
                'fair': 'औसत',
                'poor': 'कमजोर',
                'low': 'कम',
                'medium': 'मध्यम',
                'high': 'उच्च',
                'liquid_solid': 'तरल/ठोस',
                'solid': 'ठोस',
                'liquid': 'तरल',
                'at_sowing': 'बुवाई के समय',
                'days_after_sowing': 'बुवाई के बाद दिन',
                'days_after_planting': 'रोपण के बाद दिन',
                'basal_fertilizer': 'आधार खाद',
                'top_dressing': 'ऊपरी ड्रेसिंग',
                'compost': 'खाद',
                'tons_hectare': 'टन/हेक्टेयर',
                'foliar_spray': 'पत्ती स्प्रे',
                'micronutrients': 'सूक्ष्म पोषक',
                'before_planting': 'रोपण से पहले',
                'every_days': 'हर',
                'composted_manure': 'सड़ी हुई गोबर',
                'split_application': 'विभाजित आवेदन',
                'basal_npk': 'आधार NPK',
                'at_planting': 'रोपण के समय',
                'kg_hectare': 'किग्रा/हेक्टेयर',
                'excellent_health': 'मिट्टी का स्वास्थ्य उत्कृष्ट है - वर्तमान प्रथाओं को बनाए रखें',
                'good_health': 'मिट्टी का स्वास्थ्य अच्छा है - मिट्टी संरक्षण लागू करें',
                'fair_health': 'मिट्टी का स्वास्थ्य सुधार की आवश्यकता है - तत्काल कार्रवाई करें',
                'poor_health': 'मिट्टी का स्वास्थ्य कमजोर है - तुरंत हस्तक्षेप की आवश्यकता है',
                'balanced_npk': 'उर्वरता को बनाए रखने के लिए संतुलित NPK अनुपात का उपयोग करें',
                'compost_mulch': 'वार्षिक रूप से खाद या जैविक गीली घास लागू करें',
                'crop_rotation': 'मिट्टी की संरचना को बनाए रखने के लिए फसलों को घुमाएं',
                'organic_matter': 'जैविक पदार्थ को 20% बढ़ाएं (खाद/गोबर)',
                'cover_crop': 'ऑफ-सीजन में कवर क्रॉपिंग पर विचार करें',
                'monitor_ph': 'मिट्टी के pH की निगरानी करें और आवश्यकता के अनुसार समायोजित करें',
                'compost_manure': '10 टन/हेक्टेयर खाद या अच्छी तरह सड़ी हुई गोबर लागू करें',
                'microbial': 'मिट्टी की सूक्ष्मजीव को बहाल करने के लिए सूक्ष्मजीव टीकाकरण का उपयोग करें',
                'conservation': 'जुताई से बचें और संरक्षण कृषि का अभ्यास करें',
                'green_manure': 'नाइट्रोजन में सुधार के लिए हरी खाद की फसलें जोड़ें',
                'vermicompost': '15 टन/हेक्टेयर खाद को वर्मीकम्पोस्ट के साथ मिलाकर लागू करें',
                'remediation': 'मिट्टी सुधार उपचार पर विचार करें',
                'biofertilizers': 'जैव-खाद और सूक्ष्मजीव संघ का उपयोग करें',
                'crop_intensity': '1-2 मौसम के लिए फसल की तीव्रता को सीमित करें',
                'test_soil': 'भारी धातुओं और दूषकों के लिए नियमित रूप से मिट्टी का परीक्षण करें',
                'monitor_pest': 'फसल की कीट और रोग के लक्षणों की नियमित निगरानी करें',
                'plant_spacing': 'वायु संचार के लिए उचित पौधे की दूरी बनाए रखें',
                'irrigate_moisture': 'मिट्टी की नमी के आधार पर सिंचाई करें (अनुसूची पर नहीं)',
                'foliar_nutrients': '15-20 दिनों में पत्ती पोषक तत्व लागू करें',
                'ipm': 'एकीकृत कीट प्रबंधन (IPM) रणनीतियों का उपयोग करें',
                'scout_disease': 'साप्ताहिक रूप से शुरुआती रोग के संकेतों की जांच करें',
                'reduce_density': 'तनाव कम करने के लिए पौधे की घनत्व को 10-15% कम करें',
                'irrigation_frequency': 'सिंचाई की आवृत्ति को 20% बढ़ाएं',
                'growth_promoters': 'वृद्धि प्रवर्तक (अमीनो एसिड, समुद्री शैवाल निष्कर्ष) लागू करें',
                'bioprotectants': 'रोग को रोकने के लिए जैव-सुरक्षकों का उपयोग करें',
                'rice_disease': 'पत्ती विस्फोट और स्टेम बोरर की जांच करें; फेरोमोन जाल का उपयोग करें',
                'wheat_disease': 'सेप्टोरिया और जंग की निगरानी करें; यदि आवश्यक हो तो कवकनाशी लागू करें',
                'corn_disease': 'फॉल आर्मीवर्म के लिए देखें; फेरोमोन जाल और Bt का उपयोग करें',
                'tomato_disease': 'शुरुआती/देर से अंधापन के लिए जांच करें; अच्छी वायु प्रवाह सुनिश्चित करें',
                'potato_disease': 'देर से अंधापन के लिए खोज करें; सख्त सिंचाई अनुसूची बनाए रखें',
                'banana_disease': 'प्रतिरोधी किस्मों और घुमाव के साथ पनामा विल्ट को रोकें',
                'critical_n': '⚠️ गंभीर: नाइट्रोजन अत्यधिक कमी - तुरंत लागू करें',
                'warning_n': '⚠️ चेतावनी: अत्यधिक नाइट्रोजन से बीमारी में गिरावट और बीमारी हो सकती है',
                'critical_p': '⚠️ गंभीर: फास्फोरस कमी - जड़ विकास को प्रभावित करता है',
                'warning_p': '⚠️ चेतावनी: अतिरिक्त फास्फोरस सूक्ष्म पोषक को बंद कर सकता है',
                'critical_k': '⚠️ गंभीर: पोटेशियम कमी - फसल की गुणवत्ता बिगड़ेगी',
                'warning_k': '⚠️ चेतावनी: उच्च पोटेशियम पोषक असंतुलन का कारण हो सकता है',
                'critical_acidic': '⚠️ गंभीर: मिट्टी बहुत अम्लीय - चूना (2-3 टन/हेक्टेयर) जोड़ें',
                'critical_alkaline': '⚠️ गंभीर: मिट्टी बहुत क्षारीय - गंधक या सल्फ्यूरिक एसिड जोड़ें',
                'warning_rice_ph': '⚠️ चेतावनी: pH {ph} चावल के लिए बहुत अधिक है - लोहे की कमी की उम्मीद है',
                'warning_potato_ph': '⚠️ चेतावनी: pH {ph} आलू में दाग की घटना बढ़ा सकता है',
                'raise': 'बढ़ाएं',
                'lower': 'कम करें',
                'none': 'कोई नहीं',
                'ph_optimal': 'pH इष्टतम है',
                'tons_hectare_lime': 'टन/हेक्टेयर चूना',
                'tons_hectare_sulfur': 'टन/हेक्टेयर गंधक',
            }
        }
        
        # NPK deficiency thresholds (mg/kg)
        self.thresholds = {
            'N': {'deficient': 100, 'optimal': 250, 'excess': 350},
            'P': {'deficient': 15, 'optimal': 40, 'excess': 70},
            'K': {'deficient': 100, 'optimal': 200, 'excess': 300}
        }
        
        # Crop-specific nutrient requirements (kg/hectare)
        self.crop_requirements = {
            # Cereals/Grains
            'Rice': {'N': 120, 'P': 60, 'K': 60, 'Ca': 20, 'Mg': 10},
            'Wheat': {'N': 100, 'P': 50, 'K': 40, 'Ca': 15, 'Mg': 8},
            'Corn': {'N': 150, 'P': 70, 'K': 60, 'Ca': 20, 'Mg': 12},
            'Barley': {'N': 80, 'P': 40, 'K': 40, 'Ca': 10, 'Mg': 5},
            'Oats': {'N': 90, 'P': 45, 'K': 45, 'Ca': 15, 'Mg': 8},
            'Sorghum': {'N': 80, 'P': 40, 'K': 40, 'Ca': 12, 'Mg': 6},
            'Bajra': {'N': 70, 'P': 35, 'K': 35, 'Ca': 10, 'Mg': 5},
            'Ragi': {'N': 75, 'P': 40, 'K': 40, 'Ca': 12, 'Mg': 6},
            'Millet': {'N': 40, 'P': 20, 'K': 30, 'Ca': 10, 'Mg': 5},
            
            # Pulses/Legumes
            'Chickpea': {'N': 20, 'P': 50, 'K': 50, 'Ca': 20, 'Mg': 10},
            'Moong': {'N': 25, 'P': 45, 'K': 45, 'Ca': 15, 'Mg': 8},
            'Urad': {'N': 20, 'P': 50, 'K': 50, 'Ca': 20, 'Mg': 10},
            'Arhar': {'N': 20, 'P': 60, 'K': 60, 'Ca': 25, 'Mg': 12},
            'Soybean': {'N': 0, 'P': 50, 'K': 50, 'Ca': 10, 'Mg': 8},
            'Gram': {'N': 15, 'P': 45, 'K': 45, 'Ca': 18, 'Mg': 8},
            'Linseed': {'N': 40, 'P': 50, 'K': 50, 'Ca': 20, 'Mg': 10},
            'Peas': {'N': 50, 'P': 70, 'K': 90, 'Ca': 50, 'Mg': 16},
            'Kidney Bean': {'N': 30, 'P': 60, 'K': 60, 'Ca': 25, 'Mg': 12},
            'Beans': {'N': 40, 'P': 60, 'K': 80, 'Ca': 40, 'Mg': 15},
            'Oat': {'N': 90, 'P': 45, 'K': 45, 'Ca': 15, 'Mg': 8},
            'Lentils': {'N': 20, 'P': 50, 'K': 50, 'Ca': 20, 'Mg': 10},
            'Rye': {'N': 80, 'P': 40, 'K': 40, 'Ca': 10, 'Mg': 5},
            'Pepper': {'N': 140, 'P': 100, 'K': 180, 'Ca': 80, 'Mg': 20},
            
            # Oil Seeds
            'Sunflower': {'N': 80, 'P': 50, 'K': 80, 'Ca': 20, 'Mg': 10},
            'Mustard': {'N': 60, 'P': 30, 'K': 30, 'Ca': 10, 'Mg': 5},
            'Groundnut': {'N': 20, 'P': 40, 'K': 40, 'Ca': 20, 'Mg': 8},
            
            # Cash Crops
            'Cotton': {'N': 80, 'P': 40, 'K': 60, 'Ca': 15, 'Mg': 10},
            'Sugarcane': {'N': 150, 'P': 60, 'K': 120, 'Ca': 30, 'Mg': 15},
            
            # Vegetables - Root & Tuber
            'Potato': {'N': 120, 'P': 60, 'K': 150, 'Ca': 15, 'Mg': 10},
            'Carrot': {'N': 100, 'P': 60, 'K': 100, 'Ca': 50, 'Mg': 15},
            'Radish': {'N': 80, 'P': 50, 'K': 80, 'Ca': 40, 'Mg': 12},
            'Turnip': {'N': 90, 'P': 55, 'K': 90, 'Ca': 45, 'Mg': 12},
            
            # Vegetables - Leafy
            'Spinach': {'N': 120, 'P': 80, 'K': 100, 'Ca': 60, 'Mg': 20},
            'Lettuce': {'N': 100, 'P': 70, 'K': 80, 'Ca': 50, 'Mg': 18},
            'Cabbage': {'N': 110, 'P': 70, 'K': 100, 'Ca': 55, 'Mg': 18},
            
            # Vegetables - Brassicas
            'Cauliflower': {'N': 120, 'P': 80, 'K': 120, 'Ca': 60, 'Mg': 20},
            'Broccoli': {'N': 130, 'P': 85, 'K': 125, 'Ca': 65, 'Mg': 22},
            
            # Vegetables - Fruiting
            'Tomato': {'N': 150, 'P': 100, 'K': 200, 'Ca': 100, 'Mg': 20},
            'Bell Pepper': {'N': 140, 'P': 100, 'K': 180, 'Ca': 80, 'Mg': 20},
            'Cucumber': {'N': 120, 'P': 80, 'K': 150, 'Ca': 70, 'Mg': 18},
            'Zucchini': {'N': 110, 'P': 75, 'K': 140, 'Ca': 65, 'Mg': 16},
            'Okra': {'N': 100, 'P': 70, 'K': 130, 'Ca': 60, 'Mg': 15},
            
            # Vegetables - Beans & Peas
            'Green Beans': {'N': 40, 'P': 60, 'K': 80, 'Ca': 40, 'Mg': 15},
            'Green Peas': {'N': 50, 'P': 70, 'K': 90, 'Ca': 50, 'Mg': 16},
            
            # Vegetables - Alliums
            'Onion': {'N': 120, 'P': 80, 'K': 120, 'Ca': 20, 'Mg': 15},
            'Garlic': {'N': 100, 'P': 80, 'K': 100, 'Ca': 20, 'Mg': 15},
            
            # Vegetables - Fruiting (Nightshade)
            'Brinjal': {'N': 120, 'P': 80, 'K': 120, 'Ca': 30, 'Mg': 15},
            'Eggplant': {'N': 120, 'P': 80, 'K': 120, 'Ca': 30, 'Mg': 15},
            
            # Fruits
            'Banana': {'N': 300, 'P': 100, 'K': 400, 'Ca': 50, 'Mg': 60},
            'Apple': {'N': 80, 'P': 60, 'K': 100, 'Ca': 80, 'Mg': 30},
            'Mango': {'N': 100, 'P': 80, 'K': 120, 'Ca': 100, 'Mg': 40},
            'Orange': {'N': 90, 'P': 70, 'K': 110, 'Ca': 90, 'Mg': 35},
            'Grapes': {'N': 80, 'P': 60, 'K': 100, 'Ca': 70, 'Mg': 25},
            'Papaya': {'N': 150, 'P': 100, 'K': 180, 'Ca': 80, 'Mg': 35},
            'Pineapple': {'N': 100, 'P': 80, 'K': 140, 'Ca': 70, 'Mg': 25},
            'Guava': {'N': 90, 'P': 60, 'K': 100, 'Ca': 60, 'Mg': 20},
            'Lemon': {'N': 100, 'P': 75, 'K': 120, 'Ca': 85, 'Mg': 32},
            'Strawberry': {'N': 110, 'P': 80, 'K': 130, 'Ca': 70, 'Mg': 25},
            'Coconut': {'N': 180, 'P': 90, 'K': 200, 'Ca': 80, 'Mg': 50},
            'Pomegranate': {'N': 85, 'P': 65, 'K': 110, 'Ca': 75, 'Mg': 28},
            
            # Spices
            'Chili': {'N': 120, 'P': 90, 'K': 140, 'Ca': 60, 'Mg': 18},
            'Turmeric': {'N': 100, 'P': 70, 'K': 120, 'Ca': 50, 'Mg': 20},
            'Ginger': {'N': 110, 'P': 75, 'K': 130, 'Ca': 55, 'Mg': 22},
            'Coriander': {'N': 70, 'P': 50, 'K': 80, 'Ca': 40, 'Mg': 12},
            'Fenugreek': {'N': 50, 'P': 60, 'K': 70, 'Ca': 45, 'Mg': 14},
        }
        
        # Fertilizer types and their NPK content (percentage)
        self.fertilizer_types = {
            'Urea': {'N': 46, 'P': 0, 'K': 0, 'cost': 'low', 'application': 'liquid/solid'},
            'DAP': {'N': 18, 'P': 46, 'K': 0, 'cost': 'medium', 'application': 'solid'},
            'NPK 10:26:26': {'N': 10, 'P': 26, 'K': 26, 'cost': 'medium', 'application': 'solid'},
            'NPK 20:20:20': {'N': 20, 'P': 20, 'K': 20, 'cost': 'medium', 'application': 'solid'},
            'MOP': {'N': 0, 'P': 0, 'K': 60, 'cost': 'low', 'application': 'solid'},
            'Compost': {'N': 0.5, 'P': 0.3, 'K': 0.8, 'cost': 'low', 'application': 'solid'},
            'Vermicompost': {'N': 1.5, 'P': 1.0, 'K': 1.5, 'cost': 'medium', 'application': 'solid'},
            'Bone Meal': {'N': 3, 'P': 15, 'K': 0, 'cost': 'medium', 'application': 'solid'},
            'Fish Emulsion': {'N': 5, 'P': 2, 'K': 1, 'cost': 'high', 'application': 'liquid'},
        }
    
    def recommend(self, soil_data: Dict, crop: str, field_area_hectares: float = 1.0, 
                  health_score: float = 100.0, season: str = 'kharif', lang: str = 'en') -> Dict:
        """
        Generate fertilizer recommendations based on soil, crop, and health conditions
        
        Args:
            soil_data: Dictionary with N, P, K values (mg/kg) and pH
            crop: Crop name
            field_area_hectares: Size of the field (default 1 hectare)
            health_score: Soil health score (0-100)
            season: Growing season (kharif/rabi)
            lang: Language code ('en' for English, 'hi' for Hindi)
        
        Returns:
            Dictionary with fertilizer recommendations and dosages
        """
        if crop not in self.crop_requirements:
            return {'error': f'Crop {crop} not found in database'}
        
        N = soil_data.get('N', 200)
        P = soil_data.get('P', 30)
        K = soil_data.get('K', 150)
        pH = soil_data.get('pH', 6.5)
        
        # Calculate nutrient deficits
        crop_reqs = self.crop_requirements[crop]
        deficits = self._calculate_deficits(N, P, K, crop_reqs, health_score)
        
        # Adjust for pH if outside optimal range
        pH_adjustment = self._get_pH_adjustment(pH, crop, lang)
        
        # Calculate total nutrient requirements (kg/hectare)
        total_N_needed = max(0, deficits['N']) * field_area_hectares
        total_P_needed = max(0, deficits['P']) * field_area_hectares
        total_K_needed = max(0, deficits['K']) * field_area_hectares
        
        # Get fertilizer recommendations
        recommendations = self._select_fertilizers(
            total_N_needed, total_P_needed, total_K_needed, crop, season, lang
        )
        
        # Adjust recommendations based on health
        health_adjustments = self._get_health_adjustments(health_score, crop, lang)
        
        return {
            'crop': crop,
            'field_area': field_area_hectares,
            'health_score': health_score,
            'health_status': self._get_health_status(health_score, lang),
            'current_nutrients': {
                'N': round(N, 1),
                'P': round(P, 1),
                'K': round(K, 1),
                'pH': round(pH, 2)
            },
            'nutrient_deficits': {
                'N_deficit': round(deficits['N'], 1),
                'P_deficit': round(deficits['P'], 1),
                'K_deficit': round(deficits['K'], 1)
            },
            'total_nutrients_needed': {
                'N_kg': round(total_N_needed, 1),
                'P_kg': round(total_P_needed, 1),
                'K_kg': round(total_K_needed, 1)
            },
            'recommended_fertilizers': recommendations,
            'application_schedule': self._get_application_schedule(crop, season, health_score, lang),
            'soil_health_tips': health_adjustments['tips'],
            'crop_health_measures': self._get_crop_health_measures(crop, health_score, lang),
            'warnings': self._generate_warnings(N, P, K, pH, crop, lang)
        }
    
    def _calculate_deficits(self, N: float, P: float, K: float, crop_reqs: Dict, 
                           health_score: float) -> Dict:
        """Calculate nutrient deficits for the crop"""
        # Adjust crop requirements based on health score
        health_factor = 0.5 + (health_score / 100) * 0.5  # 0.5 to 1.0 factor
        
        deficits = {
            'N': max(0, crop_reqs['N'] - N * health_factor / 100),
            'P': max(0, crop_reqs['P'] - P * health_factor / 100),
            'K': max(0, crop_reqs['K'] - K * health_factor / 100)
        }
        
        return deficits
    
    def _get_pH_adjustment(self, pH: float, crop: str, lang: str = 'en') -> Dict:
        """Get pH adjustment recommendations"""
        pH_ranges = {
            'Rice': (5.5, 7.0),
            'Wheat': (6.0, 7.5),
            'Corn': (5.8, 7.0),
            'Potato': (5.0, 6.5),
            'Tomato': (6.0, 6.8),
            'Cotton': (5.5, 8.0),
        }
        
        pH_range = pH_ranges.get(crop, (6.0, 7.0))
        trans = self.translations.get(lang, self.translations['en'])
        
        if pH < pH_range[0]:
            action = trans.get('raise', 'raise')
            amount = f'{(pH_range[0] - pH) * 2:.1f} {trans.get("tons_hectare_lime", "tons/hectare of lime")}'
            return {'action': action, 'amount': amount}
        elif pH > pH_range[1]:
            action = trans.get('lower', 'lower')
            amount = f'{(pH - pH_range[1]) * 2:.1f} {trans.get("tons_hectare_sulfur", "tons/hectare of sulfur")}'
            return {'action': action, 'amount': amount}
        else:
            return {'action': trans.get('none', 'none'), 'amount': trans.get('ph_optimal', 'pH is optimal')}
    
    def _select_fertilizers(self, N_kg: float, P_kg: float, K_kg: float, 
                           crop: str, season: str, lang: str = 'en') -> List[Dict]:
        """Select best fertilizer combinations"""
        recommendations = []
        trans = self.translations.get(lang, self.translations['en'])
        
        # Prioritize based on deficits
        nutrients = {'N': N_kg, 'P': P_kg, 'K': K_kg}
        max_nutrient = max(nutrients.values())
        
        if max_nutrient == 0:
            return [{'fertilizer': trans.get('no_fert_needed', 'No additional fertilizer needed'), 
                    'quantity': 0, 'unit': trans.get('kg_hectare', 'kg/hectare')}]
        
        # Select fertilizers
        selected = []
        
        # If N is needed
        if N_kg > 10:
            selected.append(('Urea', N_kg / 46 * 100))  # Urea has 46% N
        
        # If P is high-needed, suggest DAP or NPK
        if P_kg > 20:
            if N_kg > 30:
                # Use NPK for balanced nutrition
                npk_20 = max(N_kg / 20, P_kg / 20, K_kg / 20) * 100
                selected.append(('NPK 20:20:20', npk_20))
            else:
                selected.append(('DAP', P_kg / 46 * 100))
        
        # If K is needed
        if K_kg > 15 and not any(f[0].startswith('NPK') for f in selected):
            selected.append(('MOP', K_kg / 60 * 100))
        
        # Add organic matter for soil health
        if any(n < 50 for n in nutrients.values()):
            selected.append(('Compost', 5000))  # 5 tons/hectare base application
        
        # Convert to recommendations
        for fert, qty in selected:
            fert_info = self.fertilizer_types[fert]
            # Translate cost level
            cost_map = {'low': 'low', 'medium': 'medium', 'high': 'high'}
            cost_level = trans.get(cost_map.get(fert_info['cost'], 'medium'), fert_info['cost'])
            
            # Translate application type
            app_map = {'liquid/solid': 'liquid_solid', 'solid': 'solid', 'liquid': 'liquid'}
            application_type = trans.get(app_map.get(fert_info['application'], 'solid'), fert_info['application'])
            
            recommendations.append({
                'fertilizer': fert,
                'quantity': round(qty, 1),
                'unit': trans.get('kg_hectare', 'kg/hectare'),
                'npk_content': fert_info,
                'application_type': application_type,
                'cost_level': cost_level
            })
        
        return recommendations
    
    def _get_application_schedule(self, crop: str, season: str, health_score: float, lang: str = 'en') -> List[Dict]:
        """Get fertilizer application schedule"""
        schedule = []
        trans = self.translations.get(lang, self.translations['en'])
        
        if crop in ['Rice', 'Wheat', 'Corn']:
            if health_score >= 70:
                schedule = [
                    {'timing': trans.get('at_sowing', 'At sowing'), 
                     'application': f'{trans.get("basal_fertilizer", "Basal fertilizer")} (Full P, 1/2 K, 1/3 N)'},
                    {'timing': f'30 {trans.get("days_after_sowing", "days after sowing")}', 
                     'application': f'{trans.get("top_dressing", "Top-dressing")} (1/3 N)'},
                    {'timing': f'45-50 {trans.get("days_after_sowing", "days after sowing")}', 
                     'application': f'{trans.get("top_dressing", "Top-dressing")} (1/3 N, 1/2 K)'}
                ]
            else:
                schedule = [
                    {'timing': trans.get('at_sowing', 'At sowing'), 
                     'application': f'{trans.get("basal_fertilizer", "Basal fertilizer")} (Full P, Full K, 1/2 N) + {trans.get("compost", "Compost")}'},
                    {'timing': f'20 {trans.get("days_after_sowing", "days after sowing")}', 
                     'application': f'{trans.get("top_dressing", "Top-dressing")} (1/4 N) + {trans.get("foliar_spray", "Foliar spray")}'},
                    {'timing': f'35 {trans.get("days_after_sowing", "days after sowing")}', 
                     'application': f'{trans.get("top_dressing", "Top-dressing")} (1/4 N)'},
                    {'timing': f'50 {trans.get("days_after_sowing", "days after sowing")}', 
                     'application': f'{trans.get("top_dressing", "Top-dressing")} (1/4 N) + {trans.get("micronutrients", "Micronutrients")}'}
                ]
        
        elif crop in ['Potato', 'Tomato', 'Brinjal']:
            schedule = [
                {'timing': trans.get('before_planting', 'Before planting'), 
                 'application': f'{trans.get("compost", "Compost")} (5 {trans.get("tons_hectare", "tons/hectare")}) + {trans.get("basal_fertilizer", "Basal fertilizer")}'},
                {'timing': f'30 {trans.get("days_after_planting", "days after planting")}', 
                 'application': f'{trans.get("top_dressing", "Top-dressing")} (1/2 N + K)'},
                {'timing': f'60 {trans.get("days_after_planting", "days after planting")}', 
                 'application': f'{trans.get("top_dressing", "Top-dressing")} (1/2 N)'},
                {'timing': f'{trans.get("every_days", "Every")} 15 {trans.get("days_after_planting", "days after planting")}', 
                 'application': f'{trans.get("foliar_spray", "Foliar spray")} (N + {trans.get("micronutrients", "Micronutrients")})'}
            ]
        
        elif crop in ['Banana', 'Sugarcane']:
            schedule = [
                {'timing': trans.get('at_planting', 'At planting'), 
                 'application': f'{trans.get("composted_manure", "Composted manure")} (25 {trans.get("tons_hectare", "tons/hectare")}) + {trans.get("basal_npk", "Basal NPK")}'},
                {'timing': f'45 {trans.get("days_after_planting", "days after planting")}', 
                 'application': f'{trans.get("split_application", "Split application")} (1/3 N + K)'},
                {'timing': f'90 {trans.get("days_after_planting", "days after planting")}', 
                 'application': f'{trans.get("split_application", "Split application")} (1/3 N + K)'},
                {'timing': f'135 {trans.get("days_after_planting", "days after planting")}', 
                 'application': f'{trans.get("split_application", "Split application")} (1/3 N + K)'},
                {'timing': f'{trans.get("every_days", "Every")} 30 {trans.get("days_after_planting", "days after planting")}', 
                 'application': f'{trans.get("foliar_spray", "Foliar spray")} ({trans.get("micronutrients", "Micronutrients")})'}
            ]
        
        else:
            schedule = [
                {'timing': trans.get('at_sowing', 'At sowing'), 
                 'application': trans.get('basal_fertilizer', 'Basal fertilizer')},
                {'timing': f'30 {trans.get("days_after_sowing", "days after sowing")}', 
                 'application': trans.get('top_dressing', 'Top-dressing')},
                {'timing': f'60 {trans.get("days_after_sowing", "days after sowing")}', 
                 'application': f'{trans.get("top_dressing", "Top-dressing")} if needed'}
            ]
        
        return schedule
    
    def _get_health_adjustments(self, health_score: float, crop: str, lang: str = 'en') -> Dict:
        """Get soil and crop health maintenance tips"""
        tips = []
        trans = self.translations.get(lang, self.translations['en'])
        
        if health_score >= 90:
            tips = [
                trans.get('excellent_health', 'Soil health is excellent - maintain current practices'),
                trans.get('balanced_npk', 'Use balanced NPK ratios to sustain fertility'),
                trans.get('compost_mulch', 'Apply compost or organic mulch annually'),
                trans.get('crop_rotation', 'Rotate crops to maintain soil structure')
            ]
        elif health_score >= 70:
            tips = [
                trans.get('good_health', 'Soil health is good - implement soil conservation'),
                trans.get('organic_matter', 'Increase organic matter by 20% (compost/manure)'),
                trans.get('cover_crop', 'Consider cover cropping during off-season'),
                trans.get('monitor_ph', 'Monitor soil pH and adjust if needed')
            ]
        elif health_score >= 50:
            tips = [
                trans.get('fair_health', 'Soil health needs improvement - urgent action required'),
                trans.get('compost_manure', 'Apply 10 tons/hectare compost or well-rotted manure'),
                trans.get('microbial', 'Use microbial inoculants to restore soil microbiology'),
                trans.get('conservation', 'Avoid tillage and practice conservation agriculture'),
                trans.get('green_manure', 'Add green manure crops to improve nitrogen')
            ]
        else:
            tips = [
                trans.get('poor_health', 'Soil health is poor - immediate intervention needed'),
                trans.get('vermicompost', 'Apply 15 tons/hectare compost mixed with vermicompost'),
                trans.get('remediation', 'Consider soil remediation treatments'),
                trans.get('biofertilizers', 'Use bio-fertilizers and microbial consortia'),
                trans.get('crop_intensity', 'Limit crop intensity for 1-2 seasons'),
                trans.get('test_soil', 'Test soil regularly for heavy metals and contaminants')
            ]
        
        return {'tips': tips}
    
    def _get_crop_health_measures(self, crop: str, health_score: float, lang: str = 'en') -> List[str]:
        """Get crop-specific health maintenance measures"""
        trans = self.translations.get(lang, self.translations['en'])
        
        measures = [
            trans.get('monitor_pest', 'Monitor crop regularly for pest and disease symptoms'),
            trans.get('plant_spacing', 'Maintain proper plant spacing for air circulation'),
            trans.get('irrigate_moisture', 'Irrigate based on soil moisture (not schedule)'),
            trans.get('foliar_nutrients', 'Apply foliar nutrients every 15-20 days'),
            trans.get('ipm', 'Use integrated pest management (IPM) strategies'),
            trans.get('scout_disease', 'Scout for early disease signs weekly')
        ]
        
        if health_score < 70:
            measures.extend([
                trans.get('reduce_density', 'Reduce plant density by 10-15% to reduce stress'),
                trans.get('irrigation_frequency', 'Increase irrigation frequency by 20%'),
                trans.get('growth_promoters', 'Apply growth promoters (amino acids, seaweed extract)'),
                trans.get('bioprotectants', 'Use bioprotectants to prevent disease')
            ])
        
        crop_specific = {
            'Rice': trans.get('rice_disease', 'Check for leaf blast and stem borer; use pheromone traps'),
            'Wheat': trans.get('wheat_disease', 'Monitor for Septoria and rust; apply fungicide if needed'),
            'Corn': trans.get('corn_disease', 'Watch for fall armyworm; use pheromone traps and Bt'),
            'Tomato': trans.get('tomato_disease', 'Screen for early/late blight; ensure good air flow'),
            'Potato': trans.get('potato_disease', 'Scout for late blight; maintain strict irrigation schedule'),
            'Banana': trans.get('banana_disease', 'Prevent Panama wilt with resistant varieties and rotation'),
        }
        
        if crop in crop_specific:
            measures.append(crop_specific[crop])
        
        return measures
    
    def _get_health_status(self, health_score: float, lang: str = 'en') -> str:
        """Categorize health status"""
        trans = self.translations.get(lang, self.translations['en'])
        
        if health_score >= 90:
            return trans.get('excellent', 'Excellent')
        elif health_score >= 70:
            return trans.get('good', 'Good')
        elif health_score >= 50:
            return trans.get('fair', 'Fair')
        else:
            return trans.get('poor', 'Poor')
    
    def _generate_warnings(self, N: float, P: float, K: float, pH: float, crop: str, lang: str = 'en') -> List[str]:
        """Generate warnings about critical conditions"""
        warnings = []
        trans = self.translations.get(lang, self.translations['en'])
        
        # Check for extreme nutrient levels
        if N < 50:
            warnings.append(trans.get('critical_n', '⚠️ CRITICAL: Nitrogen extremely deficient - apply immediately'))
        elif N > 400:
            warnings.append(trans.get('warning_n', '⚠️ WARNING: Excessive nitrogen may cause lodging and disease'))
        
        if P < 10:
            warnings.append(trans.get('critical_p', '⚠️ CRITICAL: Phosphorus deficient - affects root development'))
        elif P > 80:
            warnings.append(trans.get('warning_p', '⚠️ WARNING: Excess phosphorus may lock up micronutrients'))
        
        if K < 50:
            warnings.append(trans.get('critical_k', '⚠️ CRITICAL: Potassium deficient - crop quality will suffer'))
        elif K > 350:
            warnings.append(trans.get('warning_k', '⚠️ WARNING: High potassium may cause nutrient imbalance'))
        
        # pH warnings
        if pH < 5.0:
            warnings.append(trans.get('critical_acidic', '⚠️ CRITICAL: Soil very acidic - add lime (2-3 tons/hectare)'))
        elif pH > 8.5:
            warnings.append(trans.get('critical_alkaline', '⚠️ CRITICAL: Soil very alkaline - add sulfur or sulfuric acid'))
        
        # Crop-specific warnings
        if crop == 'Rice' and pH > 7.5:
            warning_msg = trans.get('warning_rice_ph', '⚠️ WARNING: pH {ph} is too high for rice - iron deficiency expected')
            warnings.append(warning_msg.format(ph=pH))
        if crop == 'Potato' and pH > 7.0:
            warning_msg = trans.get('warning_potato_ph', '⚠️ WARNING: pH {ph} may increase scab incidence in potato')
            warnings.append(warning_msg.format(ph=pH))
        
        return warnings


if __name__ == '__main__':
    # Example usage
    advisor = FertilizerAdvisor()
    
    # Sample soil data
    soil_data = {
        'pH': 6.5,
        'N': 150,  # Deficient
        'P': 25,   # Low
        'K': 180   # Adequate
    }
    
    # Get recommendations for Rice with poor soil health
    recommendation = advisor.recommend(
        soil_data=soil_data,
        crop='Rice',
        field_area_hectares=1.0,
        health_score=65,
        season='kharif'
    )
    
    print("=" * 60)
    print("FERTILIZER & CROP HEALTH RECOMMENDATION")
    print("=" * 60)
    print(f"\nCrop: {recommendation['crop']}")
    print(f"Field Area: {recommendation['field_area']} hectare(s)")
    print(f"Soil Health Score: {recommendation['health_score']}/100 ({recommendation['health_status']})")
    
    print("\nCurrent Soil Nutrients (mg/kg):")
    for nutrient, value in recommendation['current_nutrients'].items():
        print(f"  {nutrient}: {value}")
    
    print("\nNutrient Deficits:")
    for deficit, value in recommendation['nutrient_deficits'].items():
        print(f"  {deficit}: {value} kg/hectare")
    
    print("\nRecommended Fertilizers:")
    for fert in recommendation['recommended_fertilizers']:
        print(f"\n  • {fert['fertilizer']}")
        print(f"    Quantity: {fert['quantity']} {fert['unit']}")
        print(f"    Application Type: {fert['application_type']}")
    
    print("\nApplication Schedule:")
    for i, sched in enumerate(recommendation['application_schedule'], 1):
        print(f"  {i}. [{sched['timing']}] {sched['application']}")
    
    print("\nSoil Health Tips:")
    for i, tip in enumerate(recommendation['soil_health_tips'], 1):
        print(f"  {i}. {tip}")
    
    print("\nCrop Health Measures:")
    for i, measure in enumerate(recommendation['crop_health_measures'], 1):
        print(f"  {i}. {measure}")
    
    if recommendation['warnings']:
        print("\n⚠️ WARNINGS:")
        for warning in recommendation['warnings']:
            print(f"  {warning}")
