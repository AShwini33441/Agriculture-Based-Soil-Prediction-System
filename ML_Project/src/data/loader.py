"""
Soil Data Loader Module
Loads and manages soil data from various sources
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Union


class SoilDataLoader:
    """Load soil data from CSV, Excel, or generate synthetic data"""
    
    def __init__(self, data_dir: str = 'data/raw'):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def load_from_csv(self, filepath: str) -> pd.DataFrame:
        """Load soil data from CSV file"""
        df = pd.read_csv(filepath)
        print(f"Loaded {len(df)} records from {filepath}")
        return df
    
    def load_from_excel(self, filepath: str, sheet_name: str = 0) -> pd.DataFrame:
        """Load soil data from Excel file"""
        df = pd.read_excel(filepath, sheet_name=sheet_name)
        print(f"Loaded {len(df)} records from {filepath}")
        return df
    
    def generate_synthetic_data(self, n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
        """Generate synthetic soil data for demonstration"""
        np.random.seed(seed)
        
        # Feature ranges based on typical soil values
        data = {
            'N': np.random.uniform(100, 500, n_samples),           # Nitrogen (mg/kg)
            'P': np.random.uniform(10, 80, n_samples),              # Phosphorus (mg/kg)
            'K': np.random.uniform(100, 400, n_samples),            # Potassium (mg/kg)
            'pH': np.random.uniform(5.0, 8.5, n_samples),          # pH level
            'EC': np.random.uniform(0.1, 2.0, n_samples),          # Electrical conductivity
            'OC': np.random.uniform(0.3, 2.5, n_samples),          # Organic carbon (%)
            'S': np.random.uniform(5, 50, n_samples),              # Sulfur (mg/kg)
            'Zn': np.random.uniform(0.5, 5.0, n_samples),          # Zinc (mg/kg)
            'Fe': np.random.uniform(2, 20, n_samples),             # Iron (mg/kg)
            'Cu': np.random.uniform(0.2, 3.0, n_samples),          # Copper (mg/kg)
            'Mn': np.random.uniform(1, 15, n_samples),              # Manganese (mg/kg)
            'B': np.random.uniform(0.2, 2.0, n_samples),           # Boron (mg/kg)
        }
        
        df = pd.DataFrame(data)
        
        # Add target variables (simulated crop yields)
        df['crop_yield'] = self._calculate_crop_yield(df)
        
        print(f"Generated {n_samples} synthetic soil records")
        return df
    
    def _calculate_crop_yield(self, df: pd.DataFrame) -> np.ndarray:
        """Calculate simulated crop yield based on soil properties"""
        # Simplified yield calculation
        yield_score = (
            0.3 * (df['N'] / 500) +
            0.25 * (df['P'] / 80) +
            0.2 * (df['K'] / 400) +
            0.15 * (1 - abs(df['pH'] - 6.5) / 2) +
            0.1 * (df['OC'] / 2.5)
        )
        # Add noise
        yield_score += np.random.normal(0, 0.05, len(df))
        return np.clip(yield_score, 0, 1)
    
    def save_to_csv(self, df: pd.DataFrame, filename: str):
        """Save DataFrame to CSV"""
        output_path = self.data_dir / filename
        df.to_csv(output_path, index=False)
        print(f"Saved data to {output_path}")
    
    def get_data_summary(self, df: pd.DataFrame) -> dict:
        """Get summary statistics of the data"""
        return {
            'n_samples': len(df),
            'n_features': len(df.columns),
            'features': list(df.columns),
            'statistics': df.describe().to_dict()
        }


if __name__ == '__main__':
    # Example usage
    loader = SoilDataLoader()
    df = loader.generate_synthetic_data(500)
    print(df.head())
    loader.save_to_csv(df, 'soil_data.csv')