"""
Advanced Time Series Forecasting with Deep Learning and Attention Mechanisms
Main training and evaluation pipeline

Author: Data Science Team
Date: November 2025
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configure plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 6)
plt.rcParams['font.size'] = 10

print("=" * 80)
print("Advanced Time Series Forecasting with Attention Mechanisms")
print("=" * 80)


class TimeSeriesDataGenerator:
    """Generate synthetic time series data with realistic patterns"""
    
    @staticmethod
    def generate_synthetic_data(n_samples=5000, n_features=5, seed=42):
        """
        Generate complex multivariate time series with trends, seasonality, and noise
        
        Args:
            n_samples: Number of timesteps
            n_features: Number of variables
            seed: Random seed for reproducibility
            
        Returns:
            numpy array of shape (n_samples, n_features)
        """
        np.random.seed(seed)
        
        # Generate time index
        t = np.arange(n_samples)
        
        # Feature 1: Trend + Seasonality (finance-like)
        trend = 100 + 0.02 * t
        seasonal = 10 * np.sin(2 * np.pi * t / 252) + 5 * np.cos(4 * np.pi * t / 252)
        noise1 = np.random.normal(0, 2, n_samples)
        feature1 = trend + seasonal + noise1
        
        # Feature 2: Mean-reverting (sensor-like)
        mean = 50
        feature2 = np.zeros(n_samples)
        feature2[0] = mean
        for i in range(1, n_samples):
            feature2[i] = 0.95 * feature2[i-1] + 0.05 * mean + np.random.normal(0, 1.5)
        
        # Feature 3: Volatility clustering
        feature3 = np.zeros(n_samples)
        vol = 1.0
        for i in range(n_samples):
            feature3[i] = vol * np.random.normal(0, 1)
            vol = 0.7 * vol + 0.3 * abs(np.random.normal(1, 0.3))
        
        # Feature 4: Multiple seasonality
        feature4 = (15 * np.sin(2 * np.pi * t / 24) +  # Daily
                   10 * np.sin(2 * np.pi * t / 168) +  # Weekly
                   np.random.normal(0, 1, n_samples))
        
        # Feature 5: Auto-regressive with dependencies on other features
        feature5 = np.zeros(n_samples)
        for i in range(1, n_samples):
            feature5[i] = (0.7 * feature5[i-1] + 
                          0.1 * feature1[i-1] + 
                          0.1 * feature2[i-1] + 
                          np.random.normal(0, 0.5))
        
        # Stack features
        data = np.column_stack([feature1, feature2, feature3, feature4, feature5])
        return data
    
    @staticmethod
    def create_sequences(data, lookback=48, forecast_horizon=12):
        """
        Create input-output pairs for supervised learning
        
        Args:
            data: Input array of shape (n_samples, n_features)
            lookback: Number of past timesteps to use as input
            forecast_horizon: Number of future timesteps to predict
            
        Returns:
            X, y arrays of shapes (n_sequences, lookback, n_features) and (n_sequences, forecast_horizon)
        """
        X, y = [], []
        
        for i in range(len(data) - lookback - forecast_horizon + 1):
            X.append(data[i:i+lookback, :])
            y.append(data[i+lookback:i+lookback+forecast_horizon, 0])  # Predict feature 0
        
        return np.array(X), np.array(y)


class AttentionLayer(layers.Layer):
    """Multi-head attention layer for time series"""
    
    def __init__(self, num_heads=4, key_dim=64, **kwargs):
        super().__init__(**kwargs)
        self.num_heads = num_heads
        self.key_dim = key_dim
        
        self.mha = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=key_dim,
            dropout=0.1
        )
        self.layer_norm = layers.LayerNormalization(epsilon=1e-6)
        self.add = layers.Add()
    
    def call(self, x):
        """Apply multi-head attention with residual connection"""
        attn_output = self.mha(x, x)
        output = self.add([x, attn_output])
        output = self.layer_norm(output)
        return output


class AttentionTimeSeriesModel:
    """Build and train attention-based time series forecasting model"""
    
    def __init__(self, lookback=48, forecast_horizon=12, num_features=5, 
                 lstm_units=128, attention_heads=4, dropout_rate=0.2):
        """
        Initialize model architecture
        
        Args:
            lookback: Input sequence length
            forecast_horizon: Number of steps to predict ahead
            num_features: Number of input features
            lstm_units: LSTM layer units
            attention_heads: Number of attention heads
            dropout_rate: Dropout rate for regularization
        """
        self.lookback = lookback
        self.forecast_horizon = forecast_horizon
        self.num_features = num_features
        self.lstm_units = lstm_units
        self.attention_heads = attention_heads
        self.dropout_rate = dropout_rate
        self.model = None
        self.scaler = StandardScaler()
        
    def build_model(self):
        """Construct the attention-based model architecture"""
        
        inputs = layers.Input(shape=(self.lookback, self.num_features))
        
        # Encoder: Bidirectional LSTM
        x = layers.Bidirectional(layers.LSTM(
            self.lstm_units,
            return_sequences=True,
            dropout=self.dropout_rate
        ))(inputs)
        
        # Apply attention
        x = AttentionLayer(num_heads=self.attention_heads, key_dim=64)(x)
        
        # Second LSTM layer
        x = layers.LSTM(
            self.lstm_units // 2,
            return_sequences=False,
            dropout=self.dropout_rate
        )(x)
        
        # Dense layers with residual connections
        x = layers.Dropout(self.dropout_rate)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(self.dropout_rate)(x)
        x = layers.Dense(128, activation='relu')(x)
        
        # Output layer
        outputs = layers.Dense(self.forecast_horizon)(x)
        
        self.model = models.Model(inputs=inputs, outputs=outputs)
        
        # Compile with appropriate optimizer
        optimizer = keras.optimizers.Adam(learning_rate=0.001)
        self.model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae', 'mape']
        )
        
        print(f"\nModel Architecture:")
        print(f"{'='*60}")
        self.model.summary()
        
        return self.model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
        """
        Train the model with early stopping
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            epochs: Maximum training epochs
            batch_size: Batch size for training
            
        Returns:
            Training history
        """
        # Callbacks
        early_stop = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
        
        print(f"\nTraining Configuration:")
        print(f"{'='*60}")
        print(f"Epochs: {epochs}")
        print(f"Batch Size: {batch_size}")
        print(f"Training Samples: {len(X_train)}")
        print(f"Validation Samples: {len(X_val)}")
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop, reduce_lr],
            verbose=1
        )
        
        return history


class BaselineModels:
    """Simple baseline models for comparison"""
    
    @staticmethod
    def simple_lstm(X_train, y_train, X_val, y_val, forecast_horizon=12, 
                    lstm_units=64, epochs=30, batch_size=32):
        """
        Build and train a simple LSTM baseline
        
        Returns:
            Trained model
        """
        model = models.Sequential([
            layers.LSTM(lstm_units, input_shape=(X_train.shape[1], X_train.shape[2]),
                       return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(lstm_units // 2),
            layers.Dropout(0.2),
            layers.Dense(64, activation='relu'),
            layers.Dense(forecast_horizon)
        ])
        
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=5, 
                                            restore_best_weights=True)
        
        model.fit(X_train, y_train, validation_data=(X_val, y_val),
                 epochs=epochs, batch_size=batch_size, callbacks=[early_stop], verbose=0)
        
        return model
    
    @staticmethod
    def naive_forecast(y_train, y_val, forecast_horizon=12):
        """Naive baseline: repeat last value"""
        y_train_flat = y_train.reshape(-1) if y_train.ndim > 1 else y_train
        y_val_flat = y_val.reshape(-1) if y_val.ndim > 1 else y_val
        
        # Return last training value repeated for validation set
        return np.tile(y_train_flat[-1], (len(y_val), forecast_horizon))


class ModelEvaluator:
    """Comprehensive model evaluation and comparison"""
    
    @staticmethod
    def calculate_metrics(y_true, y_pred):
        """Calculate standard forecasting metrics"""
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = mean_absolute_percentage_error(y_true, y_pred)
        
        # Directional accuracy
        true_direction = np.diff(y_true.mean(axis=1)) > 0
        pred_direction = np.diff(y_pred.mean(axis=1)) > 0
        directional_accuracy = (true_direction == pred_direction).mean()
        
        return {
            'MAE': mae,
            'RMSE': rmse,
            'MAPE': mape,
            'Directional_Accuracy': directional_accuracy
        }
    
    @staticmethod
    def compare_models(y_val, attention_pred, lstm_pred, naive_pred):
        """Compare multiple models"""
        metrics_attention = ModelEvaluator.calculate_metrics(y_val, attention_pred)
        metrics_lstm = ModelEvaluator.calculate_metrics(y_val, lstm_pred)
        metrics_naive = ModelEvaluator.calculate_metrics(y_val, naive_pred)
        
        comparison_df = pd.DataFrame({
            'Attention Model': metrics_attention,
            'Simple LSTM': metrics_lstm,
            'Naive Forecast': metrics_naive
        })
        
        return comparison_df
    
    @staticmethod
    def plot_predictions(y_val, attention_pred, lstm_pred, forecast_horizon=12):
        """Visualize predictions vs actuals"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Time series comparison
        idx = np.arange(min(100, len(y_val)))
        axes[0, 0].plot(idx, y_val[idx, 0], 'o-', label='Actual', alpha=0.7)
        axes[0, 0].plot(idx, attention_pred[idx, 0], 's--', label='Attention Model', alpha=0.7)
        axes[0, 0].plot(idx, lstm_pred[idx, 0], '^--', label='Simple LSTM', alpha=0.7)
        axes[0, 0].set_title('Predictions vs Actual (First Step Ahead)')
        axes[0, 0].set_xlabel('Sample Index')
        axes[0, 0].set_ylabel('Value')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Error distribution
        errors_attention = np.abs(y_val - attention_pred).mean(axis=1)
        errors_lstm = np.abs(y_val - lstm_pred).mean(axis=1)
        axes[0, 1].hist([errors_attention, errors_lstm], label=['Attention', 'LSTM'],
                       bins=30, alpha=0.7)
        axes[0, 1].set_title('Error Distribution')
        axes[0, 1].set_xlabel('Mean Absolute Error')
        axes[0, 1].legend()
        
        # Plot 3: Multi-step forecast
        sample_idx = 10
        axes[1, 0].plot(range(forecast_horizon), y_val[sample_idx], 'o-', 
                       label='Actual', linewidth=2)
        axes[1, 0].plot(range(forecast_horizon), attention_pred[sample_idx], 's--',
                       label='Attention', linewidth=2)
        axes[1, 0].plot(range(forecast_horizon), lstm_pred[sample_idx], '^--',
                       label='LSTM', linewidth=2)
        axes[1, 0].set_title(f'Multi-step Forecast (Sample {sample_idx})')
        axes[1, 0].set_xlabel('Steps Ahead')
        axes[1, 0].set_ylabel('Value')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Metrics comparison
        metrics_attention = ModelEvaluator.calculate_metrics(y_val, attention_pred)
        metrics_lstm = ModelEvaluator.calculate_metrics(y_val, lstm_pred)
        
        metrics_data = pd.DataFrame({
            'Attention': [metrics_attention['MAE'], metrics_attention['RMSE'], 
                         metrics_attention['MAPE']],
            'LSTM': [metrics_lstm['MAE'], metrics_lstm['RMSE'], metrics_lstm['MAPE']]
        }, index=['MAE', 'RMSE', 'MAPE'])
        
        metrics_data.plot(kind='bar', ax=axes[1, 1])
        axes[1, 1].set_title('Metrics Comparison')
        axes[1, 1].set_ylabel('Error Value')
        axes[1, 1].set_xticklabels(axes[1, 1].get_xticklabels(), rotation=0)
        
        plt.tight_layout()
        return fig


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution pipeline"""
    
    print("\n[1/6] Generating synthetic time series data...")
    data = TimeSeriesDataGenerator.generate_synthetic_data(n_samples=5000, n_features=5)
    print(f"✓ Generated data shape: {data.shape}")
    
    print("\n[2/6] Preparing sequences...")
    lookback, forecast_horizon = 48, 12
    X, y = TimeSeriesDataGenerator.create_sequences(data, lookback, forecast_horizon)
    print(f"✓ Sequences created: X shape = {X.shape}, y shape = {y.shape}")
    
    # Split into train/val/test (70/15/15)
    train_size = int(0.7 * len(X))
    val_size = int(0.15 * len(X))
    
    X_train, y_train = X[:train_size], y[:train_size]
    X_val, y_val = X[train_size:train_size+val_size], y[train_size:train_size+val_size]
    X_test, y_test = X[train_size+val_size:], y[train_size+val_size:]
    
    # Normalize data
    scaler = StandardScaler()
    X_train_scaled = X_train.reshape(-1, X_train.shape[-1])
    X_train_scaled = scaler.fit_transform(X_train_scaled).reshape(X_train.shape)
    X_val_scaled = X_val.reshape(-1, X_val.shape[-1])
    X_val_scaled = scaler.transform(X_val_scaled).reshape(X_val.shape)
    X_test_scaled = X_test.reshape(-1, X_test.shape[-1])
    X_test_scaled = scaler.transform(X_test_scaled).reshape(X_test.shape)
    
    print(f"✓ Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")
    
    print("\n[3/6] Building attention-based model...")
    attention_model = AttentionTimeSeriesModel(
        lookback=lookback,
        forecast_horizon=forecast_horizon,
        num_features=5,
        lstm_units=128,
        attention_heads=4,
        dropout_rate=0.2
    )
    attention_model.build_model()
    
    print("\n[4/6] Training attention model...")
    history = attention_model.train(
        X_train_scaled, y_train,
        X_val_scaled, y_val,
        epochs=50,
        batch_size=32
    )
    print("✓ Training completed")
    
    print("\n[5/6] Training baseline models...")
    simple_lstm = BaselineModels.simple_lstm(X_train_scaled, y_train, X_val_scaled, y_val)
    naive_pred = BaselineModels.naive_forecast(y_train, y_test, forecast_horizon)
    print("✓ Baseline models trained")
    
    print("\n[6/6] Evaluating models...")
    attention_pred = attention_model.model.predict(X_test_scaled, verbose=0)
    lstm_pred = simple_lstm.predict(X_test_scaled, verbose=0)
    
    comparison_df = ModelEvaluator.compare_models(y_test, attention_pred, lstm_pred, naive_pred)
    
    print(f"\n{'='*60}")
    print("MODEL COMPARISON RESULTS")
    print(f"{'='*60}")
    print(comparison_df.to_string())
    
    # Visualization
    fig = ModelEvaluator.plot_predictions(y_test, attention_pred, lstm_pred, forecast_horizon)
    plt.savefig('predictions_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✓ Visualizations saved to 'predictions_comparison.png'")
    
    print("\n" + "="*80)
    print("PROJECT COMPLETED SUCCESSFULLY")
    print("="*80)


if __name__ == "__main__":
    main()
