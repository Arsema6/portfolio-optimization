# Time Series Forecasting for Portfolio Management Optimization

A comprehensive portfolio optimization system for GMF Investments that leverages time series forecasting, Modern Portfolio Theory (MPT), and backtesting to optimize asset allocation decisions.

## Project Overview

This project implements a systematic, data-driven approach to portfolio management using historical financial data from Tesla (TSLA), S&P 500 ETF (SPY), and Vanguard Bond ETF (BND). The system includes:

- **Exploratory Data Analysis (EDA)**: Comprehensive statistical analysis and visualization
- **Time Series Forecasting**: ARIMA model implementation for price prediction
- **Portfolio Optimization**: Modern Portfolio Theory for optimal asset allocation
- **Backtesting**: Strategy validation against traditional benchmarks

## Project Structure

```
portfolio-optimization/
├── data/
│   ├── raw/              # Raw financial data (not committed)
│   └── processed/        # Processed analysis results (not committed)
├── docs/
│   ├── images/           # Visualizations and plots (not committed)
│   ├── interim_report.md # Interim analysis report (not committed)
│   └── final_investment_memo.md # Final investment memo (not committed)
├── notebooks/
│   └── 01_data_collection.ipynb # Data collection notebook
├── scripts/
│   ├── run_analysis.py          # EDA and ARIMA modeling
│   ├── forecast_future.py       # Future forecast generation
│   ├── portfolio_optimization.py # MPT portfolio optimization
│   ├── backtesting.py           # Strategy backtesting
│   └── lstm_model.py            # LSTM model implementation
├── .gitignore
└── README.md
```

## Installation

### Prerequisites

- Python 3.11+
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone https://github.com/Arsema6/portfolio-optimization.git
cd portfolio-optimization
```

2. Install required dependencies:
```bash
pip install pandas numpy matplotlib statsmodels pmdarima scikit-learn
```

3. (Optional) For LSTM model:
```bash
pip install tensorflow
```

## Usage

### Data Preparation

Place your raw financial data in `data/raw/` with the following format:
- `TSLA.csv` - Tesla historical data
- `SPY.csv` - S&P 500 ETF historical data  
- `BND.csv` - Vanguard Bond ETF historical data

Each CSV file should contain: Date, Open, High, Low, Close, Volume columns.

### Running the Analysis

Execute scripts in order:

1. **Exploratory Data Analysis and ARIMA Modeling**:
```bash
python scripts/run_analysis.py
```
This performs comprehensive EDA, calculates risk metrics, and implements ARIMA forecasting.

2. **Future Forecast Generation**:
```bash
python scripts/forecast_future.py
```
Generates 12-month price forecasts with confidence intervals.

3. **Portfolio Optimization**:
```bash
python scripts/portfolio_optimization.py
```
Implements Modern Portfolio Theory to find optimal asset allocations.

4. **Backtesting**:
```bash
python scripts/backtesting.py
```
Validates the strategy against a benchmark portfolio.

5. **LSTM Model** (optional):
```bash
python scripts/lstm_model.py
```
Implements deep learning approach for time series forecasting.

## Key Results

### Optimal Portfolio Recommendation

**Maximum Sharpe Ratio Portfolio**:
- TSLA: 30.65%
- SPY: 68.64%
- BND: 0.70%
- Expected Annual Return: 23.84%
- Expected Annual Volatility: 25.77%
- Sharpe Ratio: 0.809

### Backtesting Performance (2025-2026)

- Strategy Total Return: 26.44%
- Benchmark Total Return: 20.72%
- Outperformance: 5.72%

## Methodology

### 1. Data Analysis
- Daily returns calculation
- Rolling volatility analysis (30-day window)
- Stationarity testing (Augmented Dickey-Fuller test)
- Risk metrics calculation (VaR, CVaR, Max Drawdown, Sharpe, Sortino)
- Outlier detection using Z-score method

### 2. Forecasting Models
- **ARIMA**: Auto-ARIMA parameter selection, ARIMA(0,1,0) for TSLA
- **LSTM**: Deep learning approach (optional, requires TensorFlow)

### 3. Portfolio Optimization
- Covariance matrix computation
- Efficient Frontier generation (10,000 simulated portfolios)
- Maximum Sharpe Ratio optimization
- Minimum Volatility optimization

### 4. Backtesting
- 18-month backtesting period (2025-2026)
- Benchmark: 60% SPY / 40% BND
- Performance metrics: Total Return, Annualized Return, Volatility, Sharpe Ratio, Max Drawdown

## Dependencies

- pandas: Data manipulation
- numpy: Numerical computing
- matplotlib: Visualization
- statsmodels: Statistical modeling
- pmdarima: Auto-ARIMA
- scikit-learn: Machine learning utilities
- tensorflow: Deep learning (optional)

## Technical Notes

- The LSTM model implementation may encounter TensorFlow compatibility issues on Windows systems
- All data files and reports are excluded from git via .gitignore
- Scripts assume data is in `data/raw/` and outputs to `data/processed/` and `docs/images/`

## Project Status

- ✅ Task 1: Data preprocessing and EDA
- ✅ Task 2: ARIMA forecasting model
- ⚠️ Task 2: LSTM model (technical issue)
- ✅ Task 3: Future forecasts with confidence intervals
- ✅ Task 4: Portfolio optimization using MPT
- ✅ Task 5: Strategy backtesting vs benchmark

## License

This project is developed for GMF Investments as part of the 10 Academy Artificial Intelligence Mastery Week 9 Challenge.

## Contact

For questions or additional information, please refer to the project documentation or contact the development team.

---

**Date**: July 7, 2026  
**Version**: 1.0  
**Status**: Complete
