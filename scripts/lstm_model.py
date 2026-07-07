import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')

# Set basic style
plt.style.use('default')

# Create directories
import os
os.makedirs('docs/images', exist_ok=True)
os.makedirs('data/processed', exist_ok=True)

print("="*60)
print("LSTM MODEL IMPLEMENTATION FOR TSLA")
print("="*60)

# Load TSLA data
print("\n1. LOADING DATA")
print("-" * 40)
tsla_data = pd.read_csv('data/raw/TSLA.csv')
tsla_data['Date'] = pd.to_datetime(tsla_data['Date'])
tsla_data.set_index('Date', inplace=True)

print(f"TSLA data loaded: {len(tsla_data)} rows from {tsla_data.index.min().date()} to {tsla_data.index.max().date()}")

# Use Close price for modeling
prices = tsla_data['Close'].values.reshape(-1, 1)

# Train-test split (chronological)
train_size = int(len(prices) * 0.8)
train, test = prices[:train_size], prices[train_size:]

print(f"Training set: {len(train)} observations")
print(f"Test set: {len(test)} observations")

# Scale the data
print("\n2. DATA SCALING")
print("-" * 40)
scaler = MinMaxScaler(feature_range=(0, 1))
train_scaled = scaler.fit_transform(train)
test_scaled = scaler.transform(test)

print("Data scaled to range [0, 1]")

# Create sequences for LSTM
print("\n3. SEQUENCE CREATION")
print("-" * 40)
def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:(i + seq_length), 0])
        y.append(data[i + seq_length, 0])
    return np.array(X), np.array(y)

seq_length = 60  # Use 60 days to predict next day
X_train, y_train = create_sequences(train_scaled, seq_length)
X_test, y_test = create_sequences(test_scaled, seq_length)

# Reshape for LSTM [samples, time steps, features]
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

print(f"Training sequences: {X_train.shape[0]}")
print(f"Test sequences: {X_test.shape[0]}")
print(f"Sequence length: {seq_length} days")

# Build LSTM model
print("\n4. BUILDING LSTM MODEL")
print("-" * 40)

model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(seq_length, 1)),
    Dropout(0.2),
    LSTM(50, return_sequences=False),
    Dropout(0.2),
    Dense(25),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')

print("LSTM model architecture:")
model.summary()

# Train the model
print("\n5. TRAINING LSTM MODEL")
print("-" * 40)
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

# Make predictions
print("\n6. GENERATING PREDICTIONS")
print("-" * 40)
lstm_predictions_scaled = model.predict(X_test)
lstm_predictions = scaler.inverse_transform(lstm_predictions_scaled)
y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))

# Calculate metrics
lstm_mae = mean_absolute_error(y_test_actual, lstm_predictions)
lstm_rmse = np.sqrt(mean_squared_error(y_test_actual, lstm_predictions))
lstm_mape = np.mean(np.abs((y_test_actual - lstm_predictions) / y_test_actual)) * 100

print(f"LSTM Model Evaluation Metrics:")
print(f"MAE: {lstm_mae:.4f}")
print(f"RMSE: {lstm_rmse:.4f}")
print(f"MAPE: {lstm_mape:.4f}%")

# Save LSTM results
lstm_results = {
    'MAE': lstm_mae,
    'RMSE': lstm_rmse,
    'MAPE': lstm_mape,
    'Sequence_Length': seq_length,
    'Training_Epochs': len(history.history['loss'])
}
pd.DataFrame([lstm_results]).to_csv('data/processed/lstm_results.csv', index=False)

# Plot predictions vs actual
print("\n7. GENERATING VISUALIZATION")
print("-" * 40)
# Create test dates for plotting
test_dates = tsla_data.index[train_size + seq_length:]

plt.figure(figsize=(14, 7))
plt.plot(test_dates, y_test_actual, label='Actual', color='blue', alpha=0.7)
plt.plot(test_dates, lstm_predictions, label='LSTM Predictions', color='red', alpha=0.7)
plt.title('TSLA LSTM Model: Predictions vs Actual Prices', fontsize=14, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Price ($)', fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('docs/images/lstm_forecast_tsla.png', dpi=300, bbox_inches='tight')
print("Saved: lstm_forecast_tsla.png")
plt.close()

# Plot training history
plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('LSTM Model Training History', fontsize=14, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss (MSE)', fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('docs/images/lstm_training_history.png', dpi=300, bbox_inches='tight')
print("Saved: lstm_training_history.png")
plt.close()

print("\n" + "="*60)
print("LSTM MODEL COMPLETE")
print("="*60)
