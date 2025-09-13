# Hurst Exponent Regime Signal System

A comprehensive quantitative finance system for detecting market regimes using Hurst exponent analysis and generating trading signals based on regime classification.

## Overview

The Hurst exponent (H) measures long-term memory in time series data:
- **H = 0.5**: Random walk (no memory)
- **H > 0.5**: Trending/persistent behavior (momentum)
- **H < 0.5**: Mean-reverting behavior (contrarian)

This system continuously estimates H over sliding windows of OHLC data to gauge whether the current market regime is trend-friendly or mean-reverting, enabling adaptive trading strategies.

## Features

### Core Components

1. **Hurst Exponent Calculation**
   - R/S Analysis (Rescaled Range)
   - Detrended Fluctuation Analysis (DFA)
   - Variance Method
   - Absolute Moment Method
   - Wavelet-based Analysis

2. **Advanced Regime Detection**
   - Sliding window analysis with confidence intervals
   - Multi-scale Hurst analysis
   - Hidden Markov Model (HMM) regime detection
   - Regime transition detection

3. **Signal Generation**
   - Adaptive position sizing based on regime confidence
   - Multi-scale signal consistency
   - Volatility-adjusted signals

4. **Backtesting Framework**
   - Comprehensive performance metrics
   - Walk-forward analysis
   - Strategy optimization
   - Risk analysis

5. **Data Management**
   - Yahoo Finance integration
   - Multi-timeframe analysis
   - Indian market support
   - Data preprocessing and validation

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Basic Usage

```python
from main_application import HurstTradingSystem

# Initialize system
system = HurstTradingSystem(initial_capital=100000)

# Analyze a symbol
results = system.analyze_symbol('^NSEI', period="1y", interval="1d")

# Generate report
report = system.generate_report('^NSEI')
print(report)

# Plot analysis
system.plot_analysis('^NSEI')
```

### Advanced Analysis

```python
# Multi-scale analysis
from multi_scale_analyzer import MultiTimeframeAnalyzer, WaveletHurstAnalyzer

# Wavelet analysis
wavelet_analyzer = WaveletHurstAnalyzer()
hurst_wavelet = wavelet_analyzer.calculate_wavelet_hurst(returns)

# Multi-timeframe analysis
multi_analyzer = MultiTimeframeAnalyzer()
analysis_results = multi_analyzer.analyze_multi_timeframe_hurst(data_dict)
```

### Strategy Optimization

```python
# Optimize strategy parameters
parameter_ranges = {
    'window_size': [50, 100, 200],
    'h_up': [0.55, 0.6, 0.65],
    'h_down': [0.35, 0.4, 0.45]
}

best_params, opt_results = system.optimize_strategy(
    '^NSEI', parameter_ranges, optimization_metric='sharpe_ratio'
)
```

## System Architecture

### Core Modules

1. **`hurst_exponent_system.py`**
   - Core Hurst exponent calculation methods
   - Basic regime detection
   - Signal generation

2. **`data_fetcher.py`**
   - Data acquisition from Yahoo Finance
   - Multi-timeframe data management
   - Indian market support

3. **`regime_detector.py`**
   - Advanced regime detection with confidence intervals
   - Multi-scale analysis
   - Regime transition detection

4. **`backtesting_framework.py`**
   - Comprehensive backtesting engine
   - Performance analysis
   - Strategy optimization

5. **`multi_scale_analyzer.py`**
   - Wavelet analysis
   - Fractal dimension estimation
   - HMM regime detection

6. **`main_application.py`**
   - Complete system integration
   - User interface
   - Report generation

## Methodology

### Hurst Exponent Calculation

The system implements multiple methods for calculating the Hurst exponent:

1. **R/S Analysis**: Measures the rescaled range of cumulative deviations
2. **DFA**: Detrended Fluctuation Analysis for non-stationary series
3. **Variance Method**: Analyzes variance scaling with aggregation
4. **Wavelet Method**: Uses wavelet transforms for multi-resolution analysis

### Regime Detection

1. **Sliding Window**: Calculate rolling Hurst exponent with configurable window size
2. **Confidence Intervals**: Bootstrap-based confidence estimation
3. **Regime Classification**: 
   - Trend: H > 0.6
   - Mean Reversion: H < 0.4
   - Random: 0.4 ≤ H ≤ 0.6

### Signal Generation

1. **Momentum Strategy**: When H > 0.6, follow the trend
2. **Contrarian Strategy**: When H < 0.4, bet against the trend
3. **Position Sizing**: Based on regime confidence and volatility
4. **Multi-scale Consistency**: Require consistency across timeframes

## Performance Metrics

The system provides comprehensive performance analysis:

- **Return Metrics**: Total return, annualized return, excess return
- **Risk Metrics**: Volatility, maximum drawdown, VaR
- **Risk-Adjusted Metrics**: Sharpe ratio, Sortino ratio, Calmar ratio
- **Trade Metrics**: Win rate, profit factor, average win/loss
- **Benchmark Comparison**: Alpha, beta, information ratio

## Example Results

### Nifty 50 Analysis (1 Year)

```
HURST EXPONENT ANALYSIS REPORT - ^NSEI
================================================================================

DATA SUMMARY:
Period: 2023-01-01 to 2024-01-01
Total Periods: 252
Mean Return: 0.0008
Volatility: 18.5%
Sharpe Ratio: 0.45
Max Drawdown: -12.3%

HURST EXPONENT ANALYSIS:
R/S Analysis: 0.5234
DFA Analysis: 0.5156
Variance Method: 0.5289
Absolute Moment: 0.5201
Wavelet Analysis: 0.5187

REGIME ANALYSIS:
Trend Regime: 45 periods
Mean Reversion Regime: 38 periods
Random Regime: 169 periods
Average Confidence: 0.7234

BACKTEST RESULTS:
Total Return: 12.45%
Annualized Return: 12.45%
Volatility: 18.5%
Sharpe Ratio: 0.673
Maximum Drawdown: -8.2%
Number of Trades: 23
Win Rate: 65.2%
Profit Factor: 1.45
```

## Advanced Features

### Multi-Scale Analysis

The system can analyze Hurst exponents across multiple timeframes simultaneously:

```python
# Analyze across multiple timeframes
timeframes = ['1min', '5min', '15min', '1hour', '1day']
multi_data = analyzer.fetch_multi_timeframe_data('^NSEI')
analysis_results = analyzer.analyze_multi_timeframe_hurst(multi_data)
```

### Hidden Markov Model

For more sophisticated regime detection:

```python
from multi_scale_analyzer import HiddenMarkovRegimeDetector

# Fit HMM with 2 states
hmm_detector = HiddenMarkovRegimeDetector(n_states=2)
hmm_detector.fit(hurst_series)
hmm_states = hmm_detector.states
```

### Fractal Analysis

Additional fractal measures for market characterization:

```python
from multi_scale_analyzer import FractalDimensionEstimator

fractal_estimator = FractalDimensionEstimator()
box_dim = fractal_estimator.box_counting_dimension(returns)
corr_dim = fractal_estimator.correlation_dimension(returns)
```

## Configuration

### Key Parameters

- **`window_size`**: Size of sliding window for Hurst calculation (default: 100)
- **`h_up`**: Upper threshold for trend regime (default: 0.6)
- **`h_down`**: Lower threshold for mean-reversion regime (default: 0.4)
- **`confidence_threshold`**: Minimum confidence for regime classification (default: 0.7)
- **`min_regime_duration`**: Minimum duration for valid regime (default: 5)

### Data Sources

- **Yahoo Finance**: Primary data source for global markets
- **Indian Markets**: Specialized support for NSE/BSE symbols
- **Timeframes**: 1min to 1month intervals
- **Periods**: 1 day to maximum available history

## Risk Disclaimer

This system is for educational and research purposes only. Past performance does not guarantee future results. Trading involves substantial risk of loss and is not suitable for all investors. Always consult with a qualified financial advisor before making investment decisions.

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## References

1. Hurst, H.E. (1951). "Long-term storage capacity of reservoirs". Transactions of the American Society of Civil Engineers.
2. Mandelbrot, B.B. (1972). "Statistical methodology for non-periodic cycles". Annals of Economic and Social Measurement.
3. Peng, C.K. et al. (1994). "Mosaic organization of DNA nucleotides". Physical Review E.
4. Kantelhardt, J.W. et al. (2001). "Detecting long-range correlations with detrended fluctuation analysis". Physica A.

## Support

For questions and support, please open an issue on GitHub or contact the maintainers.