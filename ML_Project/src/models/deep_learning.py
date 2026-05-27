"""
Deep Learning Model Module
Neural network models using PyTorch for soil prediction
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from typing import Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class SoilNN(nn.Module):
    """Neural Network for Soil Property Prediction"""
    
    def __init__(self, input_dim: int, hidden_dims: list = [128, 64, 32], output_dim: int = 1):
        super(SoilNN, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class DeepLearningTrainer:
    """Train deep learning models for soil prediction"""
    
    def __init__(self, device: Optional[str] = None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.scaler = StandardScaler()
        self.history = {'train_loss': [], 'val_loss': []}
    
    def build_model(self, input_dim: int, output_dim: int = 1) -> SoilNN:
        """Build the neural network model"""
        self.model = SoilNN(input_dim, hidden_dims=[128, 64, 32], output_dim=output_dim)
        return self.model.to(self.device)
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
              epochs: int = 100, batch_size: int = 32, lr: float = 0.001) -> Dict:
        """Train the deep learning model"""
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Convert to tensors
        X_tensor = torch.FloatTensor(X_train_scaled).to(self.device)
        y_tensor = torch.FloatTensor(y_train.reshape(-1, 1)).to(self.device)
        
        # Create data loader
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Build model if not exists
        if self.model is None:
            self.build_model(X_train.shape[1])
        
        # Loss and optimizer
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=10, factor=0.5)
        
        # Training loop
        self.model.train()
        for epoch in range(epochs):
            epoch_loss = 0
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(dataloader)
            self.history['train_loss'].append(avg_loss)
            
            if X_val is not None and y_val is not None:
                X_val_scaled = self.scaler.transform(X_val)
                X_val_tensor = torch.FloatTensor(X_val_scaled).to(self.device)
                y_val_tensor = torch.FloatTensor(y_val.reshape(-1, 1)).to(self.device)
                
                self.model.eval()
                with torch.no_grad():
                    val_outputs = self.model(X_val_tensor)
                    val_loss = criterion(val_outputs, y_val_tensor).item()
                
                self.model.train()
                self.history['val_loss'].append(val_loss)
                scheduler.step(val_loss)
                
                if (epoch + 1) % 20 == 0:
                    print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}")
            else:
                if (epoch + 1) % 20 == 0:
                    print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")
        
        return self.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        X_scaled = self.scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(X_tensor).cpu().numpy()
        
        return predictions.flatten()
    
    def save_model(self, path: str):
        """Save the model"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'scaler': self.scaler,
            'history': self.history
        }, path)
    
    def load_model(self, path: str):
        """Load the model"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model = SoilNN(
            input_dim=checkpoint.get('input_dim', 10),
            hidden_dims=[128, 64, 32],
            output_dim=1
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.scaler = checkpoint.get('scaler', self.scaler)
        self.history = checkpoint.get('history', {'train_loss': [], 'val_loss': []})
        self.model.to(self.device)


class AutoMLOptimizer:
    """AutoML-style hyperparameter optimization using Optuna"""
    
    def __init__(self, n_trials: int = 20):
        self.n_trials = n_trials
        self.best_params = None
        self.best_score = float('-inf')
        
    def optimize(self, X_train: np.ndarray, y_train: np.ndarray,
                 X_val: np.ndarray, y_val: np.ndarray) -> Dict:
        """Run hyperparameter optimization"""
        try:
            import optuna
            from optuna.samplers import TPESampler
            
            def objective(trial):
                # Suggest hyperparameters
                n_layers = trial.suggest_int('n_layers', 2, 5)
                layers = []
                for i in range(n_layers):
                    layers.append(trial.suggest_int(f'layer_{i}', 32, 256))
                
                lr = trial.suggest_float('lr', 1e-5, 1e-2, log=True)
                batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])
                dropout = trial.suggest_float('dropout', 0.1, 0.5)
                
                # Build and train model
                model = SoilNN(
                    input_dim=X_train.shape[1],
                    hidden_dims=layers,
                    output_dim=1
                ).to('cuda' if torch.cuda.is_available() else 'cpu')
                
                # Quick training
                X_scaled = StandardScaler().fit_transform(X_train)
                X_tensor = torch.FloatTensor(X_scaled)
                y_tensor = torch.FloatTensor(y_train.reshape(-1, 1))
                dataset = TensorDataset(X_tensor, y_tensor)
                dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
                
                criterion = nn.MSELoss()
                optimizer = optim.Adam(model.parameters(), lr=lr)
                
                model.train()
                for epoch in range(30):  # Quick training for optimization
                    for batch_X, batch_y in dataloader:
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        loss = criterion(outputs, batch_y)
                        loss.backward()
                        optimizer.step()
                
                # Evaluate
                model.eval()
                X_val_scaled = StandardScaler().fit_transform(X_train)
                X_val_tensor = torch.FloatTensor(X_val_scaled)
                with torch.no_grad():
                    preds = model(X_val_tensor).numpy()
                
                from sklearn.metrics import r2_score
                score = r2_score(y_train, preds)
                return score
            
            # Run optimization
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            study = optuna.create_study(direction='maximize', sampler=TPESampler())
            study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)
            
            self.best_params = study.best_params
            self.best_score = study.best_value
            
            return {
                'best_params': self.best_params,
                'best_score': self.best_score
            }
            
        except ImportError:
            return {'error': 'Optuna not installed. Run: pip install optuna'}