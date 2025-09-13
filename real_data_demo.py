"""
Real Data Demo for Hurst Exponent System
======================================

This demo fetches real market data and runs Hurst exponent analysis
using only basic Python libraries.
"""

import urllib.request
import json
import math
import random
from datetime import datetime, timedelta

class RealDataFetcher:
    """Fetch real market data using Yahoo Finance API."""
    
    def __init__(self):
        self.base_url = "https://query1.finance.yahoo.com/v8/finance/chart/"
    
    def fetch_data(self, symbol, period="1y", interval="1d"):
        """Fetch real market data from Yahoo Finance."""
        try:
            # Yahoo Finance API parameters
            params = {
                'period1': int((datetime.now() - timedelta(days=365)).timestamp()),
                'period2': int(datetime.now().timestamp()),
                'interval': interval,
                'includePrePost': 'false',
                'events': 'div,split'
            }
            
            # Build URL
            url = f"{self.base_url}{symbol}?{self._build_params(params)}"
            
            print(f"Fetching data for {symbol}...")
            print(f"URL: {url}")
            
            # Make request
            with urllib.request.urlopen(url) as response:
                data = json.loads(response.read().decode())
            
            # Parse data
            if 'chart' not in data or not data['chart']['result']:
                print(f"No data found for {symbol}")
                return None
            
            result = data['chart']['result'][0]
            timestamps = result['timestamp']
            quotes = result['indicators']['quote'][0]
            
            # Extract OHLC data
            prices = []
            for i, timestamp in enumerate(timestamps):
                if quotes['close'][i] is not None:
                    prices.append({
                        'timestamp': datetime.fromtimestamp(timestamp),
                        'open': quotes['open'][i],
                        'high': quotes['high'][i],
                        'low': quotes['low'][i],
                        'close': quotes['close'][i],
                        'volume': quotes['volume'][i] if quotes['volume'][i] else 0
                    })
            
            print(f"Fetched {len(prices)} data points for {symbol}")
            return prices
            
        except Exception as e:
            print(f"Error fetching data for {symbol}: {str(e)}")
            return None
    
    def _build_params(self, params):
        """Build URL parameters."""
        return '&'.join([f"{k}={v}" for k, v in params.items()])

class HurstCalculator:
    """Calculate Hurst exponent using R/S analysis."""
    
    def __init__(self):
        pass
    
    def calculate_hurst(self, returns, min_lag=2, max_lag=None):
        """Calculate Hurst exponent using R/S analysis."""
        if max_lag is None:
            max_lag = len(returns) // 4
        
        lags = []
        rs_values = []
        
        # Create lag values
        current_lag = min_lag
        while current_lag <= max_lag and current_lag < len(returns):
            lags.append(current_lag)
            current_lag = int(current_lag * 1.2)
        
        for lag in lags:
            if lag >= len(returns):
                continue
                
            rs = self._calculate_rs(returns, lag)
            if rs > 0:
                rs_values.append(rs)
            else:
                lags = lags[:-1]
        
        if len(rs_values) < 3:
            return 0.5
        
        # Fit power law: log(R/S) = H * log(lag) + C
        log_lags = [math.log(l) for l in lags[:len(rs_values)]]
        log_rs = [math.log(r) for r in rs_values]
        
        # Linear regression
        slope = self._linear_regression_slope(log_lags, log_rs)
        return slope
    
    def _calculate_rs(self, returns, lag):
        """Calculate R/S statistic for a given lag."""
        n = len(returns)
        if lag >= n:
            return 0
        
        # Calculate mean return
        mean_return = sum(returns) / len(returns)
        
        # Calculate deviations from mean
        deviations = [r - mean_return for r in returns]
        
        # Calculate cumulative deviations
        cumulative_deviations = []
        cumsum = 0
        for d in deviations:
            cumsum += d
            cumulative_deviations.append(cumsum)
        
        # Calculate range
        range_val = max(cumulative_deviations) - min(cumulative_deviations)
        
        # Calculate standard deviation
        variance = sum((r - mean_return) ** 2 for r in returns) / (len(returns) - 1)
        std_dev = math.sqrt(variance)
        
        if std_dev == 0:
            return 0
        
        # R/S statistic
        rs = range_val / std_dev
        return rs
    
    def _linear_regression_slope(self, x_values, y_values):
        """Calculate slope of linear regression line."""
        n = len(x_values)
        if n < 2:
            return 0
        
        # Calculate means
        x_mean = sum(x_values) / n
        y_mean = sum(y_values) / n
        
        # Calculate slope
        numerator = sum((x_values[i] - x_mean) * (y_values[i] - y_mean) for i in range(n))
        denominator = sum((x_values[i] - x_mean) ** 2 for i in range(n))
        
        if denominator == 0:
            return 0
        
        slope = numerator / denominator
        return slope

class RegimeDetector:
    """Detect market regimes using Hurst exponent."""
    
    def __init__(self, window_size=50, h_up=0.6, h_down=0.4):
        self.window_size = window_size
        self.h_up = h_up
        self.h_down = h_down
        self.calculator = HurstCalculator()
    
    def detect_regimes(self, returns):
        """Detect regimes using rolling Hurst exponent."""
        hurst_values = []
        regimes = []
        
        for i in range(self.window_size, len(returns) + 1):
            window_returns = returns[i - self.window_size:i]
            hurst = self.calculator.calculate_hurst(window_returns)
            hurst_values.append(hurst)
            
            # Classify regime
            if hurst > self.h_up:
                regimes.append('trend')
            elif hurst < self.h_down:
                regimes.append('mean_reversion')
            else:
                regimes.append('random')
        
        return hurst_values, regimes

class SimpleBacktester:
    """Simple backtesting engine."""
    
    def __init__(self, initial_capital=100000):
        self.initial_capital = initial_capital
    
    def run_backtest(self, prices, signals):
        """Run simple backtest."""
        capital = self.initial_capital
        position = 0
        equity_curve = [self.initial_capital]
        trades = []
        
        for i, (price, signal) in enumerate(zip(prices, signals)):
            # Simple position sizing
            if signal == 1:  # Long
                position = 0.5  # 50% position
            elif signal == -1:  # Short
                position = -0.5  # -50% position
            else:  # Neutral
                position = 0
            
            # Calculate portfolio value
            portfolio_value = capital + position * price
            equity_curve.append(portfolio_value)
            
            # Record trade
            if signal != 0:
                trades.append({
                    'price': price,
                    'signal': signal,
                    'position': position
                })
        
        # Calculate performance metrics
        total_return = (equity_curve[-1] - self.initial_capital) / self.initial_capital
        
        # Calculate volatility
        returns = []
        for i in range(1, len(equity_curve)):
            ret = (equity_curve[i] - equity_curve[i-1]) / equity_curve[i-1]
            returns.append(ret)
        
        if returns:
            volatility = math.sqrt(sum((r - sum(returns)/len(returns))**2 for r in returns) / len(returns))
            sharpe_ratio = (sum(returns)/len(returns)) / volatility if volatility > 0 else 0
        else:
            volatility = 0
            sharpe_ratio = 0
        
        return {
            'total_return': total_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'num_trades': len(trades),
            'equity_curve': equity_curve,
            'final_value': equity_curve[-1]
        }

def analyze_real_symbol(symbol):
    """Analyze a real symbol with Hurst exponent system."""
    print("=" * 80)
    print(f"REAL DATA ANALYSIS: {symbol}")
    print("=" * 80)
    
    # Initialize components
    fetcher = RealDataFetcher()
    calculator = HurstCalculator()
    detector = RegimeDetector(window_size=30)
    backtester = SimpleBacktester(initial_capital=100000)
    
    # Fetch real data
    data = fetcher.fetch_data(symbol)
    if not data:
        print(f"Failed to fetch data for {symbol}")
        return None
    
    # Extract prices and calculate returns
    prices = [d['close'] for d in data]
    returns = []
    for i in range(1, len(prices)):
        ret = (prices[i] - prices[i-1]) / prices[i-1]
        returns.append(ret)
    
    print(f"\nData Summary:")
    print(f"  Period: {data[0]['timestamp']} to {data[-1]['timestamp']}")
    print(f"  Data points: {len(data)}")
    print(f"  Price range: ${min(prices):.2f} - ${max(prices):.2f}")
    print(f"  Returns calculated: {len(returns)}")
    
    # Calculate overall Hurst exponent
    print(f"\nHurst Exponent Analysis:")
    overall_hurst = calculator.calculate_hurst(returns)
    print(f"  Overall Hurst Exponent: {overall_hurst:.4f}")
    
    # Interpret Hurst exponent
    if overall_hurst > 0.6:
        interpretation = "Strong Trend (Momentum Strategy Recommended)"
    elif overall_hurst > 0.5:
        interpretation = "Weak Trend"
    elif overall_hurst < 0.4:
        interpretation = "Strong Mean Reversion (Contrarian Strategy Recommended)"
    elif overall_hurst < 0.5:
        interpretation = "Weak Mean Reversion"
    else:
        interpretation = "Random Walk (Market-Neutral Strategy Recommended)"
    
    print(f"  Interpretation: {interpretation}")
    
    # Rolling regime detection
    print(f"\nRolling Regime Detection:")
    hurst_values, regimes = detector.detect_regimes(returns)
    print(f"  Regime periods analyzed: {len(regimes)}")
    
    # Count regimes
    regime_counts = {}
    for regime in regimes:
        regime_counts[regime] = regime_counts.get(regime, 0) + 1
    
    print(f"  Regime distribution:")
    for regime, count in regime_counts.items():
        percentage = count / len(regimes) * 100
        print(f"    {regime}: {count} periods ({percentage:.1f}%)")
    
    # Calculate average Hurst
    avg_hurst = sum(hurst_values) / len(hurst_values)
    print(f"  Average Hurst: {avg_hurst:.4f}")
    
    # Generate signals
    print(f"\nSignal Generation:")
    signals = []
    for regime in regimes:
        if regime == 'trend':
            signals.append(1)  # Long
        elif regime == 'mean_reversion':
            signals.append(-1)  # Short
        else:
            signals.append(0)  # Neutral
    
    # Count signals
    signal_counts = {}
    for signal in signals:
        signal_counts[signal] = signal_counts.get(signal, 0) + 1
    
    print(f"  Signal distribution:")
    print(f"    Long signals: {signal_counts.get(1, 0)}")
    print(f"    Short signals: {signal_counts.get(-1, 0)}")
    print(f"    Neutral signals: {signal_counts.get(0, 0)}")
    
    # Backtesting
    print(f"\nBacktesting Results:")
    min_len = min(len(prices), len(signals))
    backtest_results = backtester.run_backtest(prices[:min_len], signals[:min_len])
    
    print(f"  Total Return: {backtest_results['total_return']:.2%}")
    print(f"  Volatility: {backtest_results['volatility']:.2%}")
    print(f"  Sharpe Ratio: {backtest_results['sharpe_ratio']:.3f}")
    print(f"  Number of Trades: {backtest_results['num_trades']}")
    print(f"  Final Portfolio Value: ${backtest_results['final_value']:,.2f}")
    
    # Strategy insights
    print(f"\nStrategy Insights:")
    if avg_hurst > 0.6:
        market_regime = "Trending Market"
        recommendation = "Momentum strategies should perform well"
    elif avg_hurst < 0.4:
        market_regime = "Mean-Reverting Market"
        recommendation = "Contrarian strategies should perform well"
    else:
        market_regime = "Random Walk Market"
        recommendation = "Market-neutral strategies recommended"
    
    print(f"  Market Regime: {market_regime} (Avg H = {avg_hurst:.3f})")
    print(f"  Recommendation: {recommendation}")
    
    if backtest_results['total_return'] > 0:
        print(f"  Strategy Performance: Profitable ({backtest_results['total_return']:.2%})")
    else:
        print(f"  Strategy Performance: Loss ({backtest_results['total_return']:.2%})")
    
    return {
        'symbol': symbol,
        'data': data,
        'returns': returns,
        'hurst': overall_hurst,
        'avg_hurst': avg_hurst,
        'regimes': regimes,
        'signals': signals,
        'backtest_results': backtest_results
    }

def main():
    """Run real data analysis on multiple symbols."""
    print("HURST EXPONENT REGIME SIGNAL SYSTEM - REAL DATA ANALYSIS")
    print("=" * 80)
    print("This demo fetches real market data and runs Hurst exponent analysis.")
    print("Using Yahoo Finance API for live market data.")
    
    # List of symbols to analyze
    symbols = [
        'AAPL',      # Apple Inc.
        'MSFT',      # Microsoft Corp.
        'GOOGL',     # Alphabet Inc.
        'TSLA',      # Tesla Inc.
        '^GSPC',     # S&P 500
        '^IXIC',     # NASDAQ
        '^NSEI',     # Nifty 50 (Indian)
        '^NSEBANK'   # Bank Nifty (Indian)
    ]
    
    results = []
    
    for symbol in symbols:
        try:
            result = analyze_real_symbol(symbol)
            if result:
                results.append(result)
            print("\n" + "-" * 80 + "\n")
        except Exception as e:
            print(f"Error analyzing {symbol}: {str(e)}")
            print("\n" + "-" * 80 + "\n")
            continue
    
    # Summary analysis
    if results:
        print("=" * 80)
        print("MARKET-WIDE ANALYSIS SUMMARY")
        print("=" * 80)
        
        hurst_values = [r['hurst'] for r in results]
        avg_hurst_values = [r['avg_hurst'] for r in results]
        returns = [r['backtest_results']['total_return'] for r in results]
        sharpe_ratios = [r['backtest_results']['sharpe_ratio'] for r in results]
        
        print(f"Symbols analyzed: {len(results)}")
        print(f"Average Hurst exponent: {sum(hurst_values)/len(hurst_values):.4f}")
        print(f"Average return: {sum(returns)/len(returns):.2%}")
        print(f"Average Sharpe ratio: {sum(sharpe_ratios)/len(sharpe_ratios):.3f}")
        
        # Find best and worst performers
        best_return_idx = returns.index(max(returns))
        worst_return_idx = returns.index(min(returns))
        best_sharpe_idx = sharpe_ratios.index(max(sharpe_ratios))
        
        print(f"\nBest Return: {results[best_return_idx]['symbol']} ({returns[best_return_idx]:.2%})")
        print(f"Worst Return: {results[worst_return_idx]['symbol']} ({returns[worst_return_idx]:.2%})")
        print(f"Best Sharpe: {results[best_sharpe_idx]['symbol']} ({sharpe_ratios[best_sharpe_idx]:.3f})")
        
        # Regime analysis
        trend_count = sum(1 for h in hurst_values if h > 0.6)
        mean_reversion_count = sum(1 for h in hurst_values if h < 0.4)
        random_count = len(hurst_values) - trend_count - mean_reversion_count
        
        print(f"\nMarket Regime Distribution:")
        print(f"  Trend (H > 0.6): {trend_count} symbols ({trend_count/len(hurst_values):.1%})")
        print(f"  Mean Reversion (H < 0.4): {mean_reversion_count} symbols ({mean_reversion_count/len(hurst_values):.1%})")
        print(f"  Random (0.4 ≤ H ≤ 0.6): {random_count} symbols ({random_count/len(hurst_values):.1%})")
    
    print("\n" + "=" * 80)
    print("REAL DATA ANALYSIS COMPLETED!")
    print("=" * 80)
    print("The Hurst Exponent Regime Signal System successfully analyzed real market data.")
    print("Key insights:")
    print("1. Hurst exponent values indicate market memory characteristics")
    print("2. Regime detection helps identify optimal trading strategies")
    print("3. Backtesting shows strategy performance on real data")
    print("4. Multi-symbol analysis reveals market-wide patterns")

if __name__ == "__main__":
    main()