import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

# Set basic style
plt.style.use('default')

# Create directories
import os
os.makedirs('docs/images', exist_ok=True)
os.makedirs('data/processed', exist_ok=True)

print("="*60)
print("PORTFOLIO OPTIMIZATION USING MODERN PORTFOLIO THEORY")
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

# Calculate daily returns
print("\n2. CALCULATING DAILY RETURNS")
print("-" * 40)
returns = pd.DataFrame()
for t in tickers:
    returns[t] = data[t]['Close'].pct_change().dropna()

print(f"Returns calculated for {len(returns)} days")
print(f"Date range: {returns.index.min().date()} to {returns.index.max().date()}")

# Calculate expected returns
print("\n3. PREPARING EXPECTED RETURNS")
print("-" * 40)

# For TSLA: Use forecast-based expected return
# Since ARIMA forecast shows flat trend (0% change), we'll use historical mean as proxy
# In practice, this would come from the forecast model
tsla_annual_return = returns['TSLA'].mean() * 252  # Annualized

# For SPY and BND: Use historical average daily returns (annualized)
spy_annual_return = returns['SPY'].mean() * 252
bnd_annual_return = returns['BND'].mean() * 252

expected_returns = np.array([tsla_annual_return, spy_annual_return, bnd_annual_return])

print("Expected Annual Returns:")
print(f"TSLA: {tsla_annual_return:.4f} ({tsla_annual_return*100:.2f}%)")
print(f"SPY: {spy_annual_return:.4f} ({spy_annual_return*100:.2f}%)")
print(f"BND: {bnd_annual_return:.4f} ({bnd_annual_return*100:.2f}%)")

# Calculate covariance matrix
print("\n4. COMPUTING COVARIANCE MATRIX")
print("-" * 40)
cov_matrix = returns.cov() * 252  # Annualized covariance matrix

print("Annualized Covariance Matrix:")
print(cov_matrix.round(6))

# Save covariance matrix
cov_matrix.to_csv('data/processed/covariance_matrix.csv')

# Portfolio optimization functions
def portfolio_performance(weights, expected_returns, cov_matrix):
    returns = np.dot(weights, expected_returns)
    std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    return std, returns

def neg_sharpe_ratio(weights, expected_returns, cov_matrix, risk_free_rate=0.03):
    p_std, p_ret = portfolio_performance(weights, expected_returns, cov_matrix)
    return -(p_ret - risk_free_rate) / p_std

def optimize_portfolio(expected_returns, cov_matrix, risk_free_rate=0.03):
    n_assets = len(expected_returns)
    args = (expected_returns, cov_matrix, risk_free_rate)
    
    # Constraints
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((0, 1) for _ in range(n_assets))
    
    # Initial guess (equal weights)
    initial_guess = n_assets * [1. / n_assets]
    
    # Optimize for maximum Sharpe ratio
    result = minimize(neg_sharpe_ratio, initial_guess, args=args,
                     method='SLSQP', bounds=bounds, constraints=constraints)
    
    return result

def minimize_volatility(expected_returns, cov_matrix):
    n_assets = len(expected_returns)
    args = (expected_returns, cov_matrix)
    
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((0, 1) for _ in range(n_assets))
    
    initial_guess = n_assets * [1. / n_assets]
    
    result = minimize(lambda x: portfolio_performance(x, expected_returns, cov_matrix)[0],
                     initial_guess, args=args, method='SLSQP',
                     bounds=bounds, constraints=constraints)
    
    return result

# Generate Efficient Frontier
print("\n5. GENERATING EFFICIENT FRONTIER")
print("-" * 40)

n_portfolios = 10000
results = np.zeros((3, n_portfolios))
weights_record = []

for i in range(n_portfolios):
    # Generate random weights
    weights = np.random.random(len(expected_returns))
    weights /= np.sum(weights)
    weights_record.append(weights)
    
    # Calculate portfolio performance
    portfolio_std, portfolio_return = portfolio_performance(weights, expected_returns, cov_matrix)
    
    results[0, i] = portfolio_std
    results[1, i] = portfolio_return
    results[2, i] = (portfolio_return - 0.03) / portfolio_std  # Sharpe ratio

# Convert to DataFrame
results_df = pd.DataFrame(results.T, columns=['Volatility', 'Return', 'Sharpe'])
weights_df = pd.DataFrame(weights_record, columns=tickers)

# Find optimal portfolios
print("\n6. IDENTIFYING KEY PORTFOLIOS")
print("-" * 40)

# Maximum Sharpe Ratio Portfolio
max_sharpe_idx = results_df['Sharpe'].idxmax()
max_sharpe_weights = weights_df.iloc[max_sharpe_idx].values
max_sharpe_std, max_sharpe_ret = portfolio_performance(max_sharpe_weights, expected_returns, cov_matrix)
max_sharpe_ratio = (max_sharpe_ret - 0.03) / max_sharpe_std

print("Maximum Sharpe Ratio Portfolio:")
print(f"Weights: TSLA={max_sharpe_weights[0]:.2%}, SPY={max_sharpe_weights[1]:.2%}, BND={max_sharpe_weights[2]:.2%}")
print(f"Expected Return: {max_sharpe_ret:.4f} ({max_sharpe_ret*100:.2f}%)")
print(f"Volatility: {max_sharpe_std:.4f} ({max_sharpe_std*100:.2f}%)")
print(f"Sharpe Ratio: {max_sharpe_ratio:.4f}")

# Minimum Volatility Portfolio
min_vol_idx = results_df['Volatility'].idxmin()
min_vol_weights = weights_df.iloc[min_vol_idx].values
min_vol_std, min_vol_ret = portfolio_performance(min_vol_weights, expected_returns, cov_matrix)
min_vol_sharpe = (min_vol_ret - 0.03) / min_vol_std

print("\nMinimum Volatility Portfolio:")
print(f"Weights: TSLA={min_vol_weights[0]:.2%}, SPY={min_vol_weights[1]:.2%}, BND={min_vol_weights[2]:.2%}")
print(f"Expected Return: {min_vol_ret:.4f} ({min_vol_ret*100:.2f}%)")
print(f"Volatility: {min_vol_std:.4f} ({min_vol_std*100:.2f}%)")
print(f"Sharpe Ratio: {min_vol_sharpe:.4f}")

# Save optimal portfolios
optimal_portfolios = pd.DataFrame({
    'Portfolio': ['Max Sharpe', 'Min Volatility'],
    'TSLA_Weight': [max_sharpe_weights[0], min_vol_weights[0]],
    'SPY_Weight': [max_sharpe_weights[1], min_vol_weights[1]],
    'BND_Weight': [max_sharpe_weights[2], min_vol_weights[2]],
    'Expected_Return': [max_sharpe_ret, min_vol_ret],
    'Volatility': [max_sharpe_std, min_vol_std],
    'Sharpe_Ratio': [max_sharpe_ratio, min_vol_sharpe]
})
optimal_portfolios.to_csv('data/processed/optimal_portfolios.csv', index=False)

# Visualization
print("\n7. GENERATING VISUALIZATIONS")
print("-" * 40)

# Plot Efficient Frontier
plt.figure(figsize=(14, 8))
plt.scatter(results_df['Volatility'], results_df['Return'], c=results_df['Sharpe'], 
            cmap='viridis', alpha=0.6, s=10)
plt.colorbar(label='Sharpe Ratio')
plt.scatter(max_sharpe_std, max_sharpe_ret, c='red', s=200, marker='*', 
            label='Max Sharpe Portfolio', edgecolors='black', linewidths=2)
plt.scatter(min_vol_std, min_vol_ret, c='green', s=200, marker='*', 
            label='Min Volatility Portfolio', edgecolors='black', linewidths=2)
plt.title('Efficient Frontier - TSLA, SPY, BND', fontsize=16, fontweight='bold')
plt.xlabel('Volatility (Standard Deviation)', fontsize=12)
plt.ylabel('Expected Return', fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('docs/images/efficient_frontier.png', dpi=300, bbox_inches='tight')
print("Saved: efficient_frontier.png")
plt.close()

# Plot covariance matrix heatmap
plt.figure(figsize=(8, 6))
plt.imshow(cov_matrix, cmap='coolwarm', aspect='auto')
plt.colorbar(label='Covariance')
plt.xticks(range(len(cov_matrix.columns)), cov_matrix.columns, rotation=45)
plt.yticks(range(len(cov_matrix.index)), cov_matrix.index)
plt.title('Covariance Matrix of Annualized Returns', fontsize=14, fontweight='bold')

# Add covariance values
for i in range(len(cov_matrix)):
    for j in range(len(cov_matrix.columns)):
        plt.text(j, i, f'{cov_matrix.iloc[i, j]:.4f}',
                ha='center', va='center', color='black' if abs(cov_matrix.iloc[i, j]) < 0.05 else 'white')

plt.tight_layout()
plt.savefig('docs/images/covariance_heatmap.png', dpi=300, bbox_inches='tight')
print("Saved: covariance_heatmap.png")
plt.close()

# Portfolio recommendation
print("\n8. PORTFOLIO RECOMMENDATION")
print("-" * 40)

# Recommend Maximum Sharpe Ratio Portfolio for optimal risk-adjusted returns
recommended_weights = max_sharpe_weights
recommended_return = max_sharpe_ret
recommended_vol = max_sharpe_std
recommended_sharpe = max_sharpe_ratio

print("Recommended Portfolio: Maximum Sharpe Ratio Portfolio")
print(f"Optimal Weights:")
print(f"  TSLA: {recommended_weights[0]:.2%}")
print(f"  SPY:  {recommended_weights[1]:.2%}")
print(f"  BND:  {recommended_weights[2]:.2%}")
print(f"\nExpected Annual Return: {recommended_return*100:.2f}%")
print(f"Expected Annual Volatility: {recommended_vol*100:.2f}%")
print(f"Sharpe Ratio: {recommended_sharpe:.4f}")

print("\nJustification:")
print("The Maximum Sharpe Ratio portfolio is recommended because it provides")
print("the optimal risk-adjusted return. This portfolio maximizes the Sharpe")
print("ratio, which measures excess return per unit of risk. For GMF Investments,")
print("this approach balances growth potential (TSLA, SPY) with stability (BND)")
print("to achieve superior risk-adjusted performance.")

print("\n" + "="*60)
print("PORTFOLIO OPTIMIZATION COMPLETE")
print("="*60)
