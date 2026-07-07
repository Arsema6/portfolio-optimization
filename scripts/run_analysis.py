import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
import os
warnings.filterwarnings('ignore')

# Set basic style
plt.style.use('default')

# Create directories
os.makedirs('docs/images', exist_ok=True)
os.makedirs('data/processed', exist_ok=True)

print("="*60)
print("MULTI-ASSET ANALYSIS FOR PORTFOLIO OPTIMIZATION")
print("="*60)

# Load data
tickers = ['TSLA', 'SPY', 'BND']
data = {}

print("\n1. DATA LOADING")
print("-" * 40)
for ticker in tickers:
    df = pd.read_csv(f'data/raw/{ticker}.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    data[ticker] = df
    print(f"{ticker}: {len(df)} rows from {df.index.min().date()} to {df.index.max().date()}")

# Data quality assessment
print("\n2. DATA QUALITY ASSESSMENT")
print("-" * 40)
quality_summary = []
for ticker in tickers:
    df = data[ticker]
    quality_summary.append({
        'Asset': ticker,
        'Total Records': len(df),
        'Missing Values': df.isnull().sum().sum(),
        'Duplicate Dates': df.index.duplicated().sum(),
        'Date Range Start': df.index.min().date(),
        'Date Range End': df.index.max().date(),
        'Data Completeness': f"{(1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100:.2f}%"
    })

quality_df = pd.DataFrame(quality_summary)
print(quality_df.to_string(index=False))
quality_df.to_csv('data/processed/data_quality.csv', index=False)

# Feature engineering
print("\n3. FEATURE ENGINEERING")
print("-" * 40)
for ticker in tickers:
    df = data[ticker].copy()
    df['Daily_Return'] = df['Close'].pct_change() * 100
    df['Rolling_Mean_30'] = df['Close'].rolling(window=30).mean()
    df['Rolling_Std_30'] = df['Close'].rolling(window=30).std()
    df['Rolling_Volatility_30'] = df['Daily_Return'].rolling(window=30).std()
    data[ticker] = df
print("Feature engineering completed for all assets")

# Price trends visualization
print("\n4. GENERATING PRICE TRENDS VISUALIZATION")
print("-" * 40)
fig, axes = plt.subplots(3, 1, figsize=(14, 12))
for idx, ticker in enumerate(tickers):
    ax = axes[idx]
    ax.plot(data[ticker].index, data[ticker]['Close'], label=f'{ticker} Close Price', linewidth=1.5)
    ax.plot(data[ticker].index, data[ticker]['Rolling_Mean_30'], 
            label='30-Day Moving Average', linewidth=1, linestyle='--', alpha=0.7)
    ax.set_title(f'{ticker} Price Trend (2015-2026)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Price ($)', fontsize=10)
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
axes[-1].set_xlabel('Date', fontsize=10)
plt.tight_layout()
plt.savefig('docs/images/price_trends.png', dpi=300, bbox_inches='tight')
print("Saved: price_trends.png")
plt.close()

# Daily returns visualization
print("\n5. GENERATING DAILY RETURNS VISUALIZATION")
print("-" * 40)
fig, axes = plt.subplots(3, 1, figsize=(14, 10))
for idx, ticker in enumerate(tickers):
    ax = axes[idx]
    ax.plot(data[ticker].index, data[ticker]['Daily_Return'], 
            label='Daily Returns', linewidth=0.8, alpha=0.7)
    ax.axhline(y=0, color='red', linestyle='-', linewidth=0.5, alpha=0.5)
    ax.set_title(f'{ticker} Daily Returns (2015-2026)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Return (%)', fontsize=10)
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
axes[-1].set_xlabel('Date', fontsize=10)
plt.tight_layout()
plt.savefig('docs/images/daily_returns.png', dpi=300, bbox_inches='tight')
print("Saved: daily_returns.png")
plt.close()

# Returns distribution
print("\n6. GENERATING RETURNS DISTRIBUTION VISUALIZATION")
print("-" * 40)
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for idx, ticker in enumerate(tickers):
    ax = axes[idx]
    returns = data[ticker]['Daily_Return'].dropna()
    ax.hist(returns, bins=50, edgecolor='black', alpha=0.7)
    ax.axvline(returns.mean(), color='red', linestyle='dashed', linewidth=2, label=f'Mean: {returns.mean():.2f}%')
    ax.axvline(returns.median(), color='green', linestyle='dashed', linewidth=2, label=f'Median: {returns.median():.2f}%')
    ax.set_title(f'{ticker} Returns Distribution', fontsize=11, fontweight='bold')
    ax.set_xlabel('Daily Return (%)', fontsize=9)
    ax.set_ylabel('Frequency', fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('docs/images/returns_distribution.png', dpi=300, bbox_inches='tight')
print("Saved: returns_distribution.png")
plt.close()

# Rolling volatility
print("\n7. GENERATING ROLLING VOLATILITY VISUALIZATION")
print("-" * 40)
fig, axes = plt.subplots(3, 1, figsize=(14, 10))
for idx, ticker in enumerate(tickers):
    ax = axes[idx]
    ax.plot(data[ticker].index, data[ticker]['Rolling_Volatility_30'], 
            label='30-Day Rolling Volatility', linewidth=1.5, color='orange')
    ax.set_title(f'{ticker} Rolling Volatility (30-Day Window)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Volatility (%)', fontsize=10)
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
axes[-1].set_xlabel('Date', fontsize=10)
plt.tight_layout()
plt.savefig('docs/images/rolling_volatility.png', dpi=300, bbox_inches='tight')
print("Saved: rolling_volatility.png")
plt.close()

# Statistical summary
print("\n8. STATISTICAL SUMMARY OF RETURNS")
print("-" * 40)
stats_summary = []
for ticker in tickers:
    returns = data[ticker]['Daily_Return'].dropna()
    stats_summary.append({
        'Asset': ticker,
        'Mean Daily Return (%)': returns.mean(),
        'Median Daily Return (%)': returns.median(),
        'Std Dev (%)': returns.std(),
        'Min Return (%)': returns.min(),
        'Max Return (%)': returns.max(),
        'Skewness': returns.skew(),
        'Kurtosis': returns.kurtosis(),
        'Annualized Volatility (%)': returns.std() * np.sqrt(252),
        'Total Return (%)': ((data[ticker]['Close'].iloc[-1] / data[ticker]['Close'].iloc[0]) - 1) * 100
    })

stats_df = pd.DataFrame(stats_summary).round(4)
print(stats_df.to_string(index=False))
stats_df.to_csv('data/processed/statistical_summary.csv', index=False)

# Stationarity tests
print("\n9. STATIONARITY ANALYSIS (ADF TEST)")
print("-" * 40)
def perform_adf_test(series, title):
    result = adfuller(series.dropna())
    return {
        'Asset': title,
        'ADF Statistic': result[0],
        'p-value': result[1],
        'Critical Value (5%)': result[4]['5%'],
        'Is Stationary': result[1] < 0.05
    }

price_stationarity = []
for ticker in tickers:
    result = perform_adf_test(data[ticker]['Close'], f'{ticker} (Price)')
    price_stationarity.append(result)

returns_stationarity = []
for ticker in tickers:
    result = perform_adf_test(data[ticker]['Daily_Return'], f'{ticker} (Returns)')
    returns_stationarity.append(result)

stationarity_df = pd.DataFrame(price_stationarity + returns_stationarity)
print(stationarity_df.to_string(index=False))
stationarity_df.to_csv('data/processed/stationarity_tests.csv', index=False)

# Risk metrics
print("\n10. RISK METRICS CALCULATION")
print("-" * 40)
risk_metrics = []
for ticker in tickers:
    returns = data[ticker]['Daily_Return'].dropna()
    prices = data[ticker]['Close']
    
    var_95 = np.percentile(returns, 5)
    var_99 = np.percentile(returns, 1)
    cvar_95 = returns[returns <= var_95].mean()
    cvar_99 = returns[returns <= var_99].mean()
    
    cumulative = (1 + returns/100).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min() * 100
    
    risk_free_rate = 0.03
    excess_returns = returns.mean()/100 - risk_free_rate/252
    sharpe_ratio = excess_returns / (returns.std()/100) * np.sqrt(252)
    
    downside_returns = returns[returns < 0]
    downside_deviation = downside_returns.std()/100
    sortino_ratio = excess_returns / downside_deviation * np.sqrt(252) if downside_deviation > 0 else np.nan
    
    risk_metrics.append({
        'Asset': ticker,
        'VaR 95% (%)': var_95,
        'VaR 99% (%)': var_99,
        'CVaR 95% (%)': cvar_95,
        'CVaR 99% (%)': cvar_99,
        'Max Drawdown (%)': max_drawdown,
        'Sharpe Ratio': sharpe_ratio,
        'Sortino Ratio': sortino_ratio
    })

risk_df = pd.DataFrame(risk_metrics).round(4)
print(risk_df.to_string(index=False))
risk_df.to_csv('data/processed/risk_metrics.csv', index=False)

# Outlier detection
print("\n11. OUTLIER DETECTION")
print("-" * 40)
outlier_summary = []
for ticker in tickers:
    returns = data[ticker]['Daily_Return'].dropna()
    z_scores = np.abs((returns - returns.mean()) / returns.std())
    outliers = z_scores > 3
    extreme_positive = returns[returns > returns.mean() + 3*returns.std()]
    extreme_negative = returns[returns < returns.mean() - 3*returns.std()]
    
    outlier_summary.append({
        'Asset': ticker,
        'Total Outliers (|Z|>3)': outliers.sum(),
        'Extreme Positive Days': len(extreme_positive),
        'Extreme Negative Days': len(extreme_negative),
        'Max Positive Return (%)': extreme_positive.max() if len(extreme_positive) > 0 else 0,
        'Max Negative Return (%)': extreme_negative.min() if len(extreme_negative) > 0 else 0
    })

outlier_df = pd.DataFrame(outlier_summary).round(4)
print(outlier_df.to_string(index=False))
outlier_df.to_csv('data/processed/outlier_analysis.csv', index=False)

# ARIMA Model for TSLA
print("\n12. ARIMA MODEL IMPLEMENTATION (TSLA)")
print("-" * 40)
tsla_data = data['TSLA']['Close'].copy()
train_size = int(len(tsla_data) * 0.8)
train, test = tsla_data[:train_size], tsla_data[train_size:]

print(f"Training set: {len(train)} observations ({train.index.min().date()} to {train.index.max().date()})")
print(f"Test set: {len(test)} observations ({test.index.min().date()} to {test.index.max().date()})")

print("Running auto_arima for TSLA...")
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

best_order = auto_model.order
arima_model = ARIMA(train, order=best_order)
arima_fit = arima_model.fit()

print("\nARIMA Model Summary:")
print(arima_fit.summary())

# Generate forecasts
forecast_steps = len(test)
arima_forecast = arima_fit.forecast(steps=forecast_steps)
forecast_series = pd.Series(arima_forecast.values, index=test.index)

# Calculate metrics
mae = mean_absolute_error(test, forecast_series)
rmse = np.sqrt(mean_squared_error(test, forecast_series))
mape = np.mean(np.abs((test - forecast_series) / test)) * 100

print(f"\nARIMA Model Evaluation Metrics (TSLA):")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAPE: {mape:.4f}%")

# Save ARIMA results
arima_results = {
    'Parameters': str(best_order),
    'MAE': mae,
    'RMSE': rmse,
    'MAPE': mape,
    'Training_Size': len(train),
    'Test_Size': len(test)
}
pd.DataFrame([arima_results]).to_csv('data/processed/arima_results.csv', index=False)

# Plot ARIMA forecast
plt.figure(figsize=(14, 7))
plt.plot(train.index, train, label='Training Data', linewidth=1.5, alpha=0.7)
plt.plot(test.index, test, label='Test Data (Actual)', linewidth=1.5, alpha=0.7)
plt.plot(forecast_series.index, forecast_series, 
         label='ARIMA Forecast', linewidth=2, color='red', linestyle='--')
plt.title('TSLA ARIMA Model: Forecast vs Actual Prices', fontsize=14, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Price ($)', fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('docs/images/arima_forecast_tsla.png', dpi=300, bbox_inches='tight')
print("Saved: arima_forecast_tsla.png")
plt.close()

# Correlation analysis
print("\n13. CORRELATION ANALYSIS")
print("-" * 40)
returns_df = pd.DataFrame({
    'TSLA': data['TSLA']['Daily_Return'],
    'SPY': data['SPY']['Daily_Return'],
    'BND': data['BND']['Daily_Return']
}).dropna()

correlation_matrix = returns_df.corr()
print("Correlation Matrix of Daily Returns:")
print(correlation_matrix.round(4))
correlation_matrix.to_csv('data/processed/correlation_matrix.csv')

# Plot correlation heatmap
plt.figure(figsize=(8, 6))
plt.imshow(correlation_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
plt.colorbar(label='Correlation')
plt.xticks(range(len(correlation_matrix.columns)), correlation_matrix.columns, rotation=45)
plt.yticks(range(len(correlation_matrix.index)), correlation_matrix.index)
plt.title('Correlation Matrix of Daily Returns', fontsize=14, fontweight='bold')

# Add correlation values
for i in range(len(correlation_matrix)):
    for j in range(len(correlation_matrix.columns)):
        plt.text(j, i, f'{correlation_matrix.iloc[i, j]:.4f}',
                ha='center', va='center', color='black' if abs(correlation_matrix.iloc[i, j]) < 0.5 else 'white')

plt.tight_layout()
plt.savefig('docs/images/correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("Saved: correlation_heatmap.png")
plt.close()

print("\n" + "="*60)
print("ANALYSIS COMPLETE - All results saved to data/processed/")
print("Visualizations saved to docs/images/")
print("="*60)
