import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima
import warnings
warnings.filterwarnings('ignore')

# Set basic style
plt.style.use('default')

# Create directories
import os
os.makedirs('docs/images', exist_ok=True)
os.makedirs('data/processed', exist_ok=True)

print("="*60)
print("FUTURE FORECAST GENERATION USING ARIMA")
print("="*60)

# Load TSLA data
print("\n1. LOADING DATA")
print("-" * 40)
tsla_data = pd.read_csv('data/raw/TSLA.csv')
tsla_data['Date'] = pd.to_datetime(tsla_data['Date'])
tsla_data.set_index('Date', inplace=True)

print(f"TSLA data loaded: {len(tsla_data)} rows from {tsla_data.index.min().date()} to {tsla_data.index.max().date()}")

# Use Close price for forecasting
prices = tsla_data['Close']

# Train-test split (use all data for final model)
print("\n2. TRAINING FINAL MODEL")
print("-" * 40)

# Use 80% for training to match previous setup
train_size = int(len(prices) * 0.8)
train = prices[:train_size]

print(f"Training data: {len(train)} observations")

# Fit ARIMA model using auto_arima
print("Running auto_arima for final model...")
auto_model = auto_arima(train, 
                       start_p=0, start_q=0,
                       max_p=5, max_q=5,
                       seasonal=False,
                       d=1,
                       trace=False,
                       error_action='ignore',
                       suppress_warnings=True,
                       information_criterion='aic')

print(f"Best ARIMA parameters: {auto_model.order}")

# Fit final model on all data
final_model = auto_arima(prices, 
                        start_p=0, start_q=0,
                        max_p=5, max_q=5,
                        seasonal=False,
                        d=1,
                        trace=False,
                        error_action='ignore',
                        suppress_warnings=True,
                        information_criterion='aic')

# Generate future forecasts
print("\n3. GENERATING FUTURE FORECASTS")
print("-" * 40)

# Forecast 12 months ahead (approximately 252 trading days)
forecast_periods = 252
forecast, conf_int = final_model.predict(n_periods=forecast_periods, return_conf_int=True)

# Create forecast dates
last_date = tsla_data.index[-1]
forecast_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=forecast_periods, freq='B')

# Filter to trading days only (exclude weekends)
forecast_dates = forecast_dates[forecast_dates.dayofweek < 5]
forecast = forecast[:len(forecast_dates)]
conf_int = conf_int[:len(forecast_dates)]

print(f"Forecast generated for {len(forecast)} trading days (~12 months)")

# Calculate forecast statistics
print(f"\nForecast Statistics:")
print(f"Mean forecast price: ${np.mean(forecast):.2f}")
print(f"Min forecast price: ${np.min(forecast):.2f}")
print(f"Max forecast price: ${np.max(forecast):.2f}")
print(f"Current price: ${prices.iloc[-1]:.2f}")
print(f"Expected change: {((np.mean(forecast) - prices.iloc[-1]) / prices.iloc[-1] * 100):.2f}%")

# Analyze confidence intervals
print(f"\nConfidence Interval Analysis:")
print(f"Average lower bound: ${np.mean(conf_int[:, 0]):.2f}")
print(f"Average upper bound: ${np.mean(conf_int[:, 1]):.2f}")
print(f"Average interval width: ${np.mean(conf_int[:, 1] - conf_int[:, 0]):.2f}")
print(f"Average interval width (%): {np.mean((conf_int[:, 1] - conf_int[:, 0]) / forecast * 100):.2f}%")

# Save forecast results
forecast_df = pd.DataFrame({
    'Date': forecast_dates,
    'Forecast': forecast,
    'Lower_CI': conf_int[:, 0],
    'Upper_CI': conf_int[:, 1]
})
forecast_df.to_csv('data/processed/tsla_forecast.csv', index=False)

# Visualization
print("\n4. GENERATING VISUALIZATION")
print("-" * 40)

# Plot historical data and forecast
plt.figure(figsize=(16, 8))

# Plot historical data (last 2 years for clarity)
historical_cutoff = -504  # Last 504 trading days
plt.plot(tsla_data.index[historical_cutoff:], prices[historical_cutoff:], 
         label='Historical', color='blue', alpha=0.7, linewidth=2)

# Plot forecast
plt.plot(forecast_dates, forecast, label='Forecast', color='red', alpha=0.8, linewidth=2)

# Plot confidence intervals
plt.fill_between(forecast_dates, conf_int[:, 0], conf_int[:, 1], 
                 color='red', alpha=0.2, label='95% Confidence Interval')

# Add vertical line at forecast start
plt.axvline(x=last_date, color='black', linestyle='--', linewidth=1.5, label='Forecast Start')

plt.title('TSLA 12-Month Price Forecast with Confidence Intervals', fontsize=16, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Price ($)', fontsize=12)
plt.legend(fontsize=11, loc='upper left')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('docs/images/tsla_forecast_12months.png', dpi=300, bbox_inches='tight')
print("Saved: tsla_forecast_12months.png")
plt.close()

# Plot confidence interval width over time
plt.figure(figsize=(12, 6))
ci_width = (conf_int[:, 1] - conf_int[:, 0]) / forecast * 100
plt.plot(forecast_dates, ci_width, color='purple', linewidth=2)
plt.title('Forecast Uncertainty Over Time (Confidence Interval Width %)', fontsize=14, fontweight='bold')
plt.xlabel('Forecast Horizon', fontsize=12)
plt.ylabel('CI Width (%)', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('docs/images/forecast_uncertainty.png', dpi=300, bbox_inches='tight')
print("Saved: forecast_uncertainty.png")
plt.close()

print("\n" + "="*60)
print("FORECAST GENERATION COMPLETE")
print("="*60)

print("\n5. TREND ANALYSIS")
print("-" * 40)
forecast_trend = "upward" if forecast.iloc[-1] > forecast.iloc[0] else "downward"
print(f"Overall forecast trend: {forecast_trend}")
print(f"Forecast start: ${forecast.iloc[0]:.2f}")
print(f"Forecast end: ${forecast.iloc[-1]:.2f}")
print(f"Forecast change: {((forecast.iloc[-1] - forecast.iloc[0]) / forecast.iloc[0] * 100):.2f}%")

print("\n6. MARKET OPPORTUNITIES AND RISKS")
print("-" * 40)
if forecast_trend == "upward":
    print("Opportunities:")
    print("- Expected price appreciation suggests potential long position")
    print("- Momentum may continue if forecast materializes")
    print("\nRisks:")
    print("- Wide confidence intervals indicate high uncertainty")
    print("- TSLA's historical volatility could lead to significant deviations")
else:
    print("Opportunities:")
    print("- Potential for short positions if bearish forecast materializes")
    print("- Possible entry points at lower valuations")
    print("\nRisks:")
    print("- Downward trend may indicate market headwinds")
    print("- High uncertainty makes precise timing difficult")

print("\n7. FORECAST RELIABILITY ASSESSMENT")
print("-" * 40)
ci_width_array = ci_width.values if hasattr(ci_width, 'values') else ci_width
print("Short-term (1-3 months):")
print(f"- Average CI width: {np.mean(ci_width_array[:63]):.2f}%")
print("- Moderate uncertainty in near term")
print("\nMedium-term (3-6 months):")
print(f"- Average CI width: {np.mean(ci_width_array[63:126]):.2f}%")
print("- Increasing uncertainty as horizon extends")
print("\nLong-term (6-12 months):")
print(f"- Average CI width: {np.mean(ci_width_array[126:]):.2f}%")
print("- High uncertainty due to compounding prediction errors")
print("\nConclusion: Forecasts become less reliable over longer horizons. Use as directional guidance rather than precise predictions.")
