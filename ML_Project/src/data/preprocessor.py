"""
Soil Data Preprocessor Module
Handles data cleaning, transformation, and feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from typing import Tuple, Optional


class SoilPreprocessor:
    """Preprocess soil data for ML models"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_scaler = None
        
    def process(self, df: pd.DataFrame, target_column: str = 'crop_yield') -> dict:
        """Complete preprocessing pipeline"""
        # Clean data
        df_clean = self.handle_missing_values(df)
        df_clean = self.remove_outliers(df_clean)
        
        # Separate features and target
        X = df_clean.drop(columns=[target_column])
        y = df_clean[target_column]
        
        # Scale features
        X_scaled = self.scale_features(X)
        
        return {
            'X': X_scaled,
            'y': y,
            'feature_names': list(X.columns),
            'original_df': df_clean
        }
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in the dataset"""
        df = df.copy()
        
        # Check for missing values
        missing = df.isnull().sum()
        if missing.sum() > 0:
            print(f"Found {missing.sum()} missing values")
            
            # Fill numeric columns with median
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if df[col].isnull().sum() > 0:
                    df[col].fillna(df[col].median(), inplace=True)
        
        return df
    
    def remove_outliers(self, df: pd.DataFrame, method: str = 'iqr', threshold: float = 3.0) -> pd.DataFrame:
        """Remove outliers using IQR or Z-score method"""
        df = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if method == 'iqr':
            for col in numeric_cols:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - 1.5 * IQR
                upper = Q3 + 1.5 * IQR
                df = df[(df[col] >= lower) & (df[col] <= upper)]
        
        elif method == 'zscore':
            for col in numeric_cols:
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                df = df[z_scores < threshold]
        
        print(f"After outlier removal: {len(df)} samples")
        return df
    
    def scale_features(self, X: pd.DataFrame, method: str = 'standard') -> np.ndarray:
        """Scale features using StandardScaler or MinMaxScaler"""
        if method == 'standard':
            self.feature_scaler = StandardScaler()
        elif method == 'minmax':
            self.feature_scaler = MinMaxScaler()
        
        X_scaled = self.feature_scaler.fit_transform(X)
        return X_scaled
    
    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        """Inverse transform scaled features"""
        return self.feature_scaler.inverse_transform(X_scaled)
    
    def split_data(self, X: np.ndarray, y: np.ndarray, 
                   test_size: float = 0.2, random_state: int = 42) -> Tuple:
        """Split data into training and testing sets"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        print(f"Training set: {len(X_train)} samples")
        print(f"Testing set: {len(X_test)} samples")
        return X_train, X_test, y_train, y_test
    
    def create_feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create new features from existing ones"""
        df = df.copy()
        
        # NPK ratio
        df['NPK_ratio'] = df['N'] / (df['P'] + df['K'] + 1)
        
        # pH category
        df['pH_category'] = pd.cut(df['pH'], 
                                   bins=[0, 5.5, 6.5, 7.5, 9],
                                   labels=['acidic', 'neutral', 'alkaline'])
        
        # Nutrient score
        df['nutrient_score'] = (df['N']/500 + df['P']/80 + df['K']/400) / 3
        
        # Micronutrient total
        micronutrients = ['Zn', 'Fe', 'Cu', 'Mn', 'B']
        df['micronutrient_total'] = df[micronutrients].sum(axis=1)
        
        return df
    
    def get_feature_importance(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Calculate correlation with target"""
        correlations = X.corrwith(y).abs().sort_values(ascending=False)
        return correlations.to_frame(name='correlation')


if __name__ == '__main__':
    # Example usage
    from src.data.loader import SoilDataLoader
    
    loader = SoilDataLoader()
    df = loader.generate_synthetic_data(500)
    
    preprocessor = SoilPreprocessor()
    processed = preprocessor.process(df)
    
    print(f"Features: {processed['feature_names']}")
    print(f"X shape: {processed['X'].shape}")
    print(f"y shape: {processed['y'].shape}")