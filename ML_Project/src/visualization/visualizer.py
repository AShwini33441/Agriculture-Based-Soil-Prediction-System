"""
Data Visualization Module
Creates charts and dashboards for soil data analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional, List, Dict
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


class SoilVisualizer:
    """Visualize soil data and model results"""
    
    def __init__(self, output_dir: str = 'outputs/figures'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def plot_feature_distribution(self, df: pd.DataFrame, features: Optional[List] = None):
        """Plot distribution of soil features"""
        if features is None:
            features = df.select_dtypes(include=[np.number]).columns.tolist()
        
        n_features = len(features)
        n_cols = 4
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
        axes = axes.flatten() if n_features > 1 else [axes]
        
        for i, feature in enumerate(features):
            axes[i].hist(df[feature], bins=30, edgecolor='black', alpha=0.7)
            axes[i].set_title(f'{feature} Distribution')
            axes[i].set_xlabel(feature)
            axes[i].set_ylabel('Frequency')
        
        # Hide empty subplots
        for i in range(n_features, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        self._save_figure('feature_distribution.png')
        return fig
    
    def plot_correlation_matrix(self, df: pd.DataFrame):
        """Plot correlation matrix heatmap"""
        numeric_df = df.select_dtypes(include=[np.number])
        corr = numeric_df.corr()
        
        plt.figure(figsize=(14, 10))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', 
                    cmap='RdYlBu_r', center=0,
                    square=True, linewidths=0.5)
        plt.title('Soil Properties Correlation Matrix', fontsize=14)
        plt.tight_layout()
        self._save_figure('correlation_matrix.png')
        return plt.gcf()
    
    def plot_feature_importance(self, importance_df: pd.DataFrame, top_n: int = 10):
        """Plot feature importance from model"""
        if importance_df.empty:
            print("No feature importance data available")
            return
        
        plt.figure(figsize=(10, 6))
        top_features = importance_df.head(top_n)
        
        sns.barplot(x='Importance', y='Feature', data=top_features, palette='viridis')
        plt.title('Top Feature Importance', fontsize=14)
        plt.xlabel('Importance Score')
        plt.ylabel('Feature')
        plt.tight_layout()
        self._save_figure('feature_importance.png')
        return plt.gcf()
    
    def plot_model_comparison(self, results_df: pd.DataFrame):
        """Plot model performance comparison"""
        if results_df.empty:
            print("No model results available")
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # R2 Score
        axes[0].barh(results_df['Model'], results_df['R2 Score'], color='steelblue')
        axes[0].set_xlabel('R² Score')
        axes[0].set_title('Model Comparison: R² Score')
        axes[0].set_xlim(0, 1)
        
        # RMSE
        axes[1].barh(results_df['Model'], results_df['RMSE'], color='coral')
        axes[1].set_xlabel('RMSE')
        axes[1].set_title('Model Comparison: RMSE')
        
        # MAE
        axes[2].barh(results_df['Model'], results_df['MAE'], color='mediumseagreen')
        axes[2].set_xlabel('MAE')
        axes[2].set_title('Model Comparison: MAE')
        
        plt.tight_layout()
        self._save_figure('model_comparison.png')
        return fig
    
    def plot_actual_vs_predicted(self, y_actual: np.ndarray, y_predicted: np.ndarray, model_name: str = 'Model'):
        """Plot actual vs predicted values"""
        plt.figure(figsize=(10, 8))
        
        plt.scatter(y_actual, y_predicted, alpha=0.5, edgecolors='k', linewidth=0.5)
        
        # Perfect prediction line
        min_val = min(y_actual.min(), y_predicted.min())
        max_val = max(y_actual.max(), y_predicted.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
        
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title(f'{model_name}: Actual vs Predicted')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        self._save_figure(f'actual_vs_predicted_{model_name.lower().replace(" ", "_")}.png')
        return plt.gcf()
    
    def plot_residuals(self, y_actual: np.ndarray, y_predicted: np.ndarray):
        """Plot residual analysis"""
        residuals = y_actual - y_predicted
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Residuals distribution
        axes[0].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
        axes[0].axvline(x=0, color='r', linestyle='--', lw=2)
        axes[0].set_xlabel('Residuals')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Residuals Distribution')
        
        # Residuals vs predicted
        axes[1].scatter(y_predicted, residuals, alpha=0.5, edgecolors='k', linewidth=0.5)
        axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[1].set_xlabel('Predicted Values')
        axes[1].set_ylabel('Residuals')
        axes[1].set_title('Residuals vs Predicted')
        
        plt.tight_layout()
        self._save_figure('residuals_analysis.png')
        return fig
    
    def plot_crop_recommendation(self, recommendations: List[Dict]):
        """Plot crop recommendation scores"""
        crops = [r['crop'] for r in recommendations]
        scores = [r['suitability_score'] * 100 for r in recommendations]
        
        plt.figure(figsize=(10, 6))
        colors = plt.cm.RdYlGn(np.array(scores) / 100)
        
        bars = plt.barh(crops, scores, color=colors, edgecolor='black')
        plt.xlabel('Suitability Score (%)')
        plt.title('Crop Recommendations Based on Soil Properties')
        plt.xlim(0, 100)
        
        # Add score labels
        for bar, score in zip(bars, scores):
            plt.text(score + 1, bar.get_y() + bar.get_height()/2, 
                    f'{score:.1f}%', va='center')
        
        plt.tight_layout()
        self._save_figure('crop_recommendations.png')
        return plt.gcf()
    
    def plot_soil_properties_radar(self, soil_props: Dict, crop_req: Dict = None):
        """Plot soil properties as radar chart"""
        features = ['N', 'P', 'K', 'pH', 'EC', 'OC']
        
        # Normalize values for radar
        max_values = {'N': 500, 'P': 80, 'K': 400, 'pH': 9, 'EC': 2, 'OC': 3}
        values = [soil_props.get(f, 0) / max_values.get(f, 1) for f in features]
        
        # Close the polygon
        values += values[:1]
        
        angles = np.linspace(0, 2 * np.pi, len(features), endpoint=False).tolist()
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
        ax.plot(angles, values, 'o-', linewidth=2, label='Current Soil')
        ax.fill(angles, values, alpha=0.25)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(features)
        ax.set_title('Soil Properties Profile', fontsize=14)
        plt.tight_layout()
        self._save_figure('soil_radar.png')
        return fig
    
    def _save_figure(self, filename: str):
        """Save figure to output directory"""
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        print(f"Saved: {filepath}")
    
    def show_plots(self):
        """Display all plots"""
        plt.show()
    
    def close_all(self):
        """Close all open figures"""
        plt.close('all')


if __name__ == '__main__':
    # Example usage
    from src.data.loader import SoilDataLoader
    from src.data.preprocessor import SoilPreprocessor
    
    # Load data
    loader = SoilDataLoader()
    df = loader.generate_synthetic_data(500)
    
    # Create visualizations
    visualizer = SoilVisualizer()
    
    # Plot distributions
    visualizer.plot_feature_distribution(df)
    
    # Plot correlation
    visualizer.plot_correlation_matrix(df)
    
    print("\nVisualization complete!")