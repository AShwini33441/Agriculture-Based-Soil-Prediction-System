"""
Utility Functions Module
Common helper functions for the soil prediction system
"""

import os
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd


def ensure_dir(directory: str) -> Path:
    """Ensure directory exists, create if not"""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: Dict, filepath: str):
    """Save data to JSON file"""
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Saved to {filepath}")


def load_json(filepath: str) -> Dict:
    """Load data from JSON file"""
    with open(filepath, 'r') as f:
        return json.load(f)


def save_pickle(obj: Any, filepath: str):
    """Save object to pickle file"""
    with open(filepath, 'wb') as f:
        pickle.dump(obj, f)
    print(f"Saved to {filepath}")


def load_pickle(filepath: str) -> Any:
    """Load object from pickle file"""
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def format_number(num: float, decimals: int = 2) -> str:
    """Format number with specified decimals"""
    return f"{num:.{decimals}f}"


def get_project_root() -> Path:
    """Get project root directory"""
    return Path(__file__).parent.parent


def list_files(directory: str, extension: str = None) -> List[Path]:
    """List files in directory, optionally filtered by extension"""
    path = Path(directory)
    if extension:
        return list(path.glob(f"*.{extension}"))
    return list(path.glob("*"))


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """Calculate regression metrics"""
    from sklearn.metrics import (
        mean_squared_error, 
        mean_absolute_error, 
        r2_score
    )
    
    return {
        'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
        'mae': mean_absolute_error(y_true, y_pred),
        'r2': r2_score(y_true, y_pred),
        'mape': np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    }


def normalize_values(values: np.ndarray, min_val: float = None, max_val: float = None) -> np.ndarray:
    """Normalize values to 0-1 range"""
    if min_val is None:
        min_val = values.min()
    if max_val is None:
        max_val = values.max()
    
    return (values - min_val) / (max_val - min_val)


def denormalize_values(values: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    """Denormalize values from 0-1 range"""
    return values * (max_val - min_val) + min_val


class Config:
    """Configuration manager"""
    
    def __init__(self, config_file: str = 'config.json'):
        self.config_file = config_file
        self.config = self._load_default_config()
        
        if os.path.exists(config_file):
            self.config.update(load_json(config_file))
    
    def _load_default_config(self) -> Dict:
        """Load default configuration"""
        return {
            'data': {
                'raw_dir': 'data/raw',
                'processed_dir': 'data/processed',
                'test_size': 0.2,
                'random_state': 42
            },
            'models': {
                'models_dir': 'models',
                'n_estimators': 100,
                'max_depth': 10
            },
            'visualization': {
                'output_dir': 'outputs/figures',
                'dpi': 150
            }
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get config value using dot notation"""
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k, default)
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any):
        """Set config value using dot notation"""
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def save(self):
        """Save configuration to file"""
        save_json(self.config, self.config_file)


# Example utility functions
def print_section(title: str, width: int = 60):
    """Print a formatted section header"""
    print("\n" + "=" * width)
    print(title.center(width))
    print("=" * width)


def print_dict(data: Dict, indent: int = 2):
    """Print dictionary in formatted way"""
    for key, value in data.items():
        print(f"{' ' * indent}{key}: {value}")


if __name__ == '__main__':
    # Test utilities
    print("Testing utility functions...")
    
    config = Config()
    print(f"Data directory: {config.get('data.raw_dir')}")
    print(f"Test size: {config.get('data.test_size')}")