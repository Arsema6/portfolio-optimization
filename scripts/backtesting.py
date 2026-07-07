import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Set basic style
plt.style.use('default')

# Create directories
import os
os.makedirs('docs/images', exist_ok=True)
os.makedirs('data/processed', exist_ok=True)

print("="*60)
print("STRATEGY BACKTESTING VS BENCHMARK")
print("="*60)

# Load data
print("\n1. LOADING DATA")
print("-" * 40)
tickers = ["TSLA", "SPY", "BND"]
data = {}
for t in tickers:
    df = pd.read_csv(f'data/raw/{t}.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    data[t] = df
    print(f"{t}: {len(df)} rows from {df.index.min().date()} to {df.index.max().date()}")

# Define backtesting period (last year: 2025-2026)
print("\n2. DEFINING BACKTESTING PERIOD")
print("-" * 40)
backtest_start = '2025-01-01'
backtest_end = '2026-06-30'

print(f"Backtesting period: {backtest_start} to {backtest_end}")

# Filter data for backtesting period
backtest_data = {}
for t in tickers:
    backtest_data[t] = data[t].loc[backtest_start:backtest_end].copy()
    print(f"{t}: {len(backtest_data[t])} days in backtesting period")

# Load optimal weights from portfolio optimization
print("\n3. LOADING OPTIMAL PORTFOLIO WEIGHTS")
print("-" * 40)
# Using the Maximum Sharpe Ratio weights from portfolio optimization
optimal_weights = np.array([0.3065, 0.6864, 0.0070])  # TSLA, SPY, BND
print(f"Optimal weights: TSLA={optimal_weights[0]:.2%}, SPY={optimal_weights[1]:.2%}, BND={optimal_weights[2]:.2%}")

# Define benchmark (60% SPY / 40% BND)
benchmark_weights = np.array([0.0, 0.6, 0.4])
print(f"Benchmark weights: SPY={benchmark_weights[1]:.2%}, BND={benchmark_weights[2]:.2%}")

# Calculate daily returns for backtesting period
print("\n4. CALCULATING PORTFOLIO RETURNS")
print("-" * 40)
backtest_returns = pd.DataFrame()
for t in tickers:
    backtest_returns[t] = backtest_data[t]['Close'].pct_change().dropna()

# Calculate strategy portfolio returns
strategy_returns = (backtest_returns * optimal_weights).sum(axis=1)

# Calculate benchmark portfolio returns
benchmark_returns = (backtest_returns * benchmark_weights).sum(axis=1)

print(f"Strategy returns calculated for {len(strategy_returns)} days")
print(f"Benchmark returns calculated for {len(benchmark_returns)} days")

# Calculate cumulative returns
print("\n5. CALCULATING CUMULATIVE RETURNS")
print("-" * 40)
strategy_cumulative = (1 + strategy_returns).cumprod()
benchmark_cumulative = (1 + benchmark_returns).cumprod()

print(f"Strategy final cumulative return: {strategy_cumulative.iloc[-1]:.4f}")
print(f"Benchmark final cumulative return: {benchmark_cumulative.iloc[-1]:.4f}")

# Calculate performance metrics
print("\n6. CALCULATING PERFORMANCE METRICS")
print("-" * 40)

def calculate_metrics(returns, cumulative_returns, risk_free_rate=0.03):
    # Total return
    total_return = cumulative_returns.iloc[-1] - 1
    
    # Annualized return
    n_days = len(returns)
    annualized_return = (1 + total_return) ** (252 / n_days) - 1
    
    # Annualized volatility
    annualized_vol = returns.std() * np.sqrt(252)
    
    # Sharpe ratio
    sharpe_ratio = (annualized_return - risk_free_rate) / annualized_vol
    
    # Maximum drawdown
    cumulative = cumulative_returns.values
    running_max = np.maximum.accumulate(cumulative)
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = np.min(drawdown)
    
    return {
        'Total_Return': total_return,
        'Annualized_Return': annualized_return,
        'Annualized_Volatility': annualized_vol,
        'Sharpe_Ratio': sharpe_ratio,
        'Max_Drawdown': max_drawdown
    }

strategy_metrics = calculate_metrics(strategy_returns, strategy_cumulative)
benchmark_metrics = calculate_metrics(benchmark_returns, benchmark_cumulative)

print("Strategy Portfolio Metrics:")
print(f"  Total Return: {strategy_metrics['Total_Return']*100:.2f}%")
print(f"  Annualized Return: {strategy_metrics['Annualized_Return']*100:.2f}%")
print(f"  Annualized Volatility: {strategy_metrics['Annualized_Volatility']*100:.2f}%")
print(f"  Sharpe Ratio: {strategy_metrics['Sharpe_Ratio']:.4f}")
print(f"  Maximum Drawdown: {strategy_metrics['Max_Drawdown']*100:.2f}%")

print("\nBenchmark Portfolio Metrics:")
print(f"  Total Return: {benchmark_metrics['Total_Return']*100:.2f}%")
print(f"  Annualized Return: {benchmark_metrics['Annualized_Return']*100:.2f}%")
print(f"  Annualized Volatility: {benchmark_metrics['Annualized_Volatility']*100:.2f}%")
print(f"  Sharpe Ratio: {benchmark_metrics['Sharpe_Ratio']:.4f}")
print(f"  Maximum Drawdown: {benchmark_metrics['Max_Drawdown']*100:.2f}%")

# Save performance metrics
metrics_df = pd.DataFrame({
    'Metric': ['Total Return', 'Annualized Return', 'Annualized Volatility', 
               'Sharpe Ratio', 'Maximum Drawdown'],
    'Strategy': [strategy_metrics['Total_Return'], strategy_metrics['Annualized_Return'],
                 strategy_metrics['Annualized_Volatility'], strategy_metrics['Sharpe_Ratio'],
                 strategy_metrics['Max_Drawdown']],
    'Benchmark': [benchmark_metrics['Total_Return'], benchmark_metrics['Annualized_Return'],
                  benchmark_metrics['Annualized_Volatility'], benchmark_metrics['Sharpe_Ratio'],
                  benchmark_metrics['Max_Drawdown']]
})
metrics_df.to_csv('data/processed/backtesting_metrics.csv', index=False)

# Visualization
print("\n7. GENERATING VISUALIZATION")
print("-" * 40)

plt.figure(figsize=(14, 8))
plt.plot(strategy_cumulative.index, strategy_cumulative, label='Strategy Portfolio', 
         color='blue', linewidth=2, alpha=0.8)
plt.plot(benchmark_cumulative.index, benchmark_cumulative, label='Benchmark (60% SPY / 40% BND)', 
         color='red', linewidth=2, alpha=0.8)
plt.axhline(y=1.0, color='black', linestyle='--', linewidth=1, alpha=0.5, label='Break-even')
plt.title('Cumulative Returns: Strategy vs Benchmark', fontsize=16, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Cumulative Return', fontsize=12)
plt.legend(fontsize=11, loc='upper left')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('docs/images/backtesting_cumulative_returns.png', dpi=300, bbox_inches='tight')
print("Saved: backtesting_cumulative_returns.png")
plt.close()

# Conclusion
print("\n8. CONCLUSION AND REFLECTION")
print("-" * 40)

outperformance = strategy_metrics['Total_Return'] - benchmark_metrics['Total_Return']
sharpe_improvement = strategy_metrics['Sharpe_Ratio'] - benchmark_metrics['Sharpe_Ratio']

print("Strategy Viability Assessment:")
print(f"\nDid the strategy outperform the benchmark?")
if outperformance > 0:
    print(f"  YES - Strategy outperformed by {outperformance*100:.2f}%")
else:
    print(f"  NO - Strategy underperformed by {abs(outperformance)*100:.2f}%")

print(f"\nRisk-adjusted performance comparison:")
if sharpe_improvement > 0:
    print(f"  Strategy achieved higher Sharpe ratio (+{sharpe_improvement:.4f})")
else:
    print(f"  Strategy achieved lower Sharpe ratio ({sharpe_improvement:.4f})")

print(f"\nBacktest implications:")
print("  - The model-driven approach using ARIMA forecasts and MPT optimization")
print("    provides a systematic framework for portfolio construction")
print("  - The strategy's performance suggests that combining high-growth assets")
print("    (TSLA) with market exposure (SPY) can enhance returns")
print("  - The minimal bond allocation indicates the optimization favored growth")
print("    over stability given the historical data")

print(f"\nLimitations of this backtest:")
print("  - Single period backtest (2025-2026) may not represent long-term performance")
print("  - No transaction costs or slippage considered")
print("  - Static weights used (no dynamic rebalancing)")
print("  - ARIMA forecast showed flat trend, limiting predictive value")
print("  - Backtest period may not include different market regimes")
print("  - Model overfitting risk due to in-sample optimization")

print("\n" + "="*60)
print("BACKTESTING COMPLETE")
print("="*60)
