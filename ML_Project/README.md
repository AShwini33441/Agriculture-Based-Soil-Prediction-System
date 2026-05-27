# Soil Prediction System

A machine learning-based agriculture system for predicting soil properties and recommending suitable crops.

## Features

- **Soil Property Prediction**: Predict pH, nitrogen, phosphorus, and potassium levels
- **Crop Recommendation**: Suggest optimal crops based on soil analysis
- **Data Visualization**: Interactive dashboard for data exploration
- **ML Models**: Multiple algorithms including Random Forest, XGBoost, and Neural Networks

## Project Structure

```
├── data/                    # Data files
│   ├── raw/                # Raw soil data
│   └── processed/          # Processed data
├── src/                    # Source code
│   ├── data/               # Data collection & preprocessing
│   ├── models/             # ML models
│   ├── visualization/      # Dashboard & plots
│   └── utils/              # Utility functions
├── notebooks/              # Jupyter notebooks
├── tests/                  # Unit tests
├── requirements.txt        # Dependencies
└── README.md              # This file
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Data Collection & Preprocessing

```python
from src.data.loader import SoilDataLoader
from src.data.preprocessor import SoilPreprocessor

# Load soil data
loader = SoilDataLoader()
data = loader.load_from_csv('data/raw/soil_data.csv')

# Preprocess data
preprocessor = SoilPreprocessor()
processed_data = preprocessor.process(data)
```

### 2. Train ML Models

```python
from src.models.trainer import ModelTrainer

trainer = ModelTrainer()
trainer.train_all_models(X_train, y_train)
trainer.evaluate_all_models(X_test, y_test)
```

### 3. Crop Recommendation

```python
from src.models.predictor import SoilPredictor
from src.models.recommender import CropRecommender

predictor = SoilPredictor('models/trained_model.pkl')
soil_properties = predictor.predict(input_features)

recommender = CropRecommender()
crops = recommender.recommend(soil_properties)
```

### 4. Run Dashboard

```bash
python src/visualization/dashboard.py
```

## Models Used

- Random Forest Regressor
- XGBoost Regressor
- Gradient Boosting Regressor
- Support Vector Regression
- Neural Network (MLP)

## Data Features

| Feature | Description |
|---------|-------------|
| N | Nitrogen content (mg/kg) |
| P | Phosphorus content (mg/kg) |
| K | Potassium content (mg/kg) |
| pH | Soil pH level |
| EC | Electrical conductivity (dS/m) |
| OC | Organic carbon (%) |
| S | Sulfur content (mg/kg) |
| Zn | Zinc content (mg/kg) |
| Fe | Iron content (mg/kg) |
| Cu | Copper content (mg/kg) |
| Mn | Manganese content (mg/kg) |
| B | Boron content (mg/kg) |

## Output Targets

- **Soil Properties**: pH, N, P, K levels
- **Crop Recommendation**: Suitable crops for given soil conditions

## License

MIT License