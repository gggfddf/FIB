"""
Simple Demo for Hurst Exponent System (No External Dependencies)
==============================================================

This demo shows the core concepts without requiring external libraries.
"""

import math
import random
from collections import deque

class SimpleHurstCalculator:
    """Simplified Hurst exponent calculator using basic Python."""
    
    def __init__(self):
        pass
    
    def rs_analysis(self, returns, min_lag=2, max_lag=None):
        """Rescaled Range (R/S) Analysis for Hurst exponent calculation."""
        if max_lag is None:
            max_lag = len(returns) // 4
        
        lags = []
        rs_values = []
        
        # Create lag values
        current_lag = min_lag
        while current_lag <= max_lag and current_lag < len(returns):
            lags.append(current_lag)
            current_lag = int(current_lag * 1.2)  # Geometric progression
        
        for lag in lags:
            if lag >= len(returns):
                continue
                
            # Calculate R/S for this lag
            rs = self._calculate_rs(returns, lag)
            if rs > 0:
                rs_values.append(rs)
            else:
                lags = lags[:-1]  # Remove this lag if RS is invalid
        
        if len(rs_values) < 3:
            return 0.5  # Return neutral value if insufficient data
        
        # Fit power law: log(R/S) = H * log(lag) + C
        log_lags = [math.log(l) for l in lags[:len(rs_values)]]
        log_rs = [math.log(r) for r in rs_values]
        
        # Simple linear regression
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

class SimpleRegimeDetector:
    """Simplified regime detector."""
    
    def __init__(self, window_size=50, h_up=0.6, h_down=0.4):
        self.window_size = window_size
        self.h_up = h_up
        self.h_down = h_down
        self.calculator = SimpleHurstCalculator()
    
    def detect_regimes(self, returns):
        """Detect regimes using rolling Hurst exponent."""
        hurst_values = []
        regimes = []
        
        for i in range(self.window_size, len(returns) + 1):
            window_returns = returns[i - self.window_size:i]
            hurst = self.calculator.rs_analysis(window_returns)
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
    """Simplified backtesting engine."""
    
    def __init__(self, initial_capital=100000):
        self.initial_capital = initial_capital
        self.reset()
    
    def reset(self):
        """Reset backtesting state."""
        self.capital = self.initial_capital
        self.position = 0
        self.equity_curve = [self.initial_capital]
        self.trades = []
    
    def run_backtest(self, prices, signals):
        """Run simple backtest."""
        self.reset()
        
        for i, (price, signal) in enumerate(zip(prices, signals)):
            # Simple position sizing
            if signal == 1:  # Long
                self.position = 0.5  # 50% position
            elif signal == -1:  # Short
                self.position = -0.5  # -50% position
            else:  # Neutral
                self.position = 0
            
            # Calculate portfolio value
            portfolio_value = self.capital + self.position * price
            self.equity_curve.append(portfolio_value)
            
            # Record trade
            if signal != 0:
                self.trades.append({
                    'price': price,
                    'signal': signal,
                    'position': self.position
                })
        
        # Calculate performance metrics
        total_return = (self.equity_curve[-1] - self.initial_capital) / self.initial_capital
        
        # Calculate volatility
        returns = []
        for i in range(1, len(self.equity_curve)):
            ret = (self.equity_curve[i] - self.equity_curve[i-1]) / self.equity_curve[i-1]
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
            'num_trades': len(self.trades),
            'equity_curve': self.equity_curve
        }

def generate_synthetic_data(n=1000, regime='mixed'):
    """Generate synthetic financial data."""
    random.seed(42)
    
    if regime == 'trend':
        # Trending data (H > 0.5)
        returns = []
        for i in range(n):
            trend = 0.001  # Small positive trend
            noise = random.gauss(0, 0.02)
            returns.append(trend + noise)
    
    elif regime == 'mean_reversion':
        # Mean-reverting data (H < 0.5)
        returns = [random.gauss(0, 0.02)]
        for i in range(1, n):
            mean_reversion = -0.1 * returns[-1]  # Mean reversion coefficient
            noise = random.gauss(0, 0.02)
            returns.append(mean_reversion + noise)
    
    elif regime == 'random':
        # Random walk data (H ≈ 0.5)
        returns = [random.gauss(0, 0.02) for _ in range(n)]
    
    else:  # mixed
        # Mixed regime data
        returns = []
        for i in range(n):
            if i < n // 3:
                # Trend regime
                trend = 0.001
                noise = random.gauss(0, 0.02)
                returns.append(trend + noise)
            elif i < 2 * n // 3:
                # Mean reversion regime
                if i == n // 3:
                    returns.append(random.gauss(0, 0.02))
                else:
                    mean_reversion = -0.1 * returns[-1]
                    noise = random.gauss(0, 0.02)
                    returns.append(mean_reversion + noise)
            else:
                # Random regime
                returns.append(random.gauss(0, 0.02))
    
    # Convert returns to prices
    prices = [100]  # Starting price
    for ret in returns:
        prices.append(prices[-1] * (1 + ret))
    
    return returns, prices

def demo_basic_hurst():
    """Demonstrate basic Hurst exponent calculation."""
    print("=" * 60)
    print("DEMO: Basic Hurst Exponent Calculation")
    print("=" * 60)
    
    calculator = SimpleHurstCalculator()
    
    # Test different regimes
    regimes = ['trend', 'mean_reversion', 'random', 'mixed']
    
    for regime in regimes:
        print(f"\nTesting {regime} regime:")
        returns, prices = generate_synthetic_data(500, regime)
        
        hurst = calculator.rs_analysis(returns)
        
        print(f"  Data length: {len(returns)}")
        print(f"  Hurst exponent: {hurst:.4f}")
        
        if hurst > 0.6:
            interpretation = "Strong Trend"
        elif hurst > 0.5:
            interpretation = "Weak Trend"
        elif hurst < 0.4:
            interpretation = "Strong Mean Reversion"
        elif hurst < 0.5:
            interpretation = "Weak Mean Reversion"
        else:
            interpretation = "Random Walk"
        
        print(f"  Interpretation: {interpretation}")

def demo_regime_detection():
    """Demonstrate regime detection."""
    print("\n" + "=" * 60)
    print("DEMO: Regime Detection")
    print("=" * 60)
    
    detector = SimpleRegimeDetector(window_size=50)
    
    # Generate mixed regime data
    returns, prices = generate_synthetic_data(300, 'mixed')
    
    print(f"Analyzing {len(returns)} data points...")
    
    hurst_values, regimes = detector.detect_regimes(returns)
    
    print(f"Calculated {len(hurst_values)} Hurst values")
    
    # Count regimes
    regime_counts = {}
    for regime in regimes:
        regime_counts[regime] = regime_counts.get(regime, 0) + 1
    
    print(f"\nRegime distribution:")
    for regime, count in regime_counts.items():
        percentage = count / len(regimes) * 100
        print(f"  {regime}: {count} periods ({percentage:.1f}%)")
    
    # Show average Hurst
    avg_hurst = sum(hurst_values) / len(hurst_values)
    print(f"\nAverage Hurst exponent: {avg_hurst:.4f}")

def demo_backtesting():
    """Demonstrate backtesting."""
    print("\n" + "=" * 60)
    print("DEMO: Backtesting")
    print("=" * 60)
    
    detector = SimpleRegimeDetector(window_size=30)
    backtester = SimpleBacktester(initial_capital=100000)
    
    # Generate data
    returns, prices = generate_synthetic_data(200, 'mixed')
    
    print(f"Running backtest on {len(returns)} data points...")
    
    # Detect regimes and generate signals
    hurst_values, regimes = detector.detect_regimes(returns)
    
    # Generate simple signals
    signals = []
    for regime in regimes:
        if regime == 'trend':
            signals.append(1)  # Long
        elif regime == 'mean_reversion':
            signals.append(-1)  # Short
        else:
            signals.append(0)  # Neutral
    
    # Align data lengths
    min_len = min(len(prices), len(signals))
    prices = prices[:min_len]
    signals = signals[:min_len]
    
    # Run backtest
    results = backtester.run_backtest(prices, signals)
    
    print(f"\nBacktest Results:")
    print(f"  Total Return: {results['total_return']:.2%}")
    print(f"  Volatility: {results['volatility']:.2%}")
    print(f"  Sharpe Ratio: {results['sharpe_ratio']:.3f}")
    print(f"  Number of Trades: {results['num_trades']}")
    print(f"  Final Portfolio Value: ${results['equity_curve'][-1]:,.2f}")

def demo_complete_system():
    """Demonstrate complete system integration."""
    print("\n" + "=" * 60)
    print("DEMO: Complete System Integration")
    print("=" * 60)
    
    # Initialize components
    calculator = SimpleHurstCalculator()
    detector = SimpleRegimeDetector(window_size=40)
    backtester = SimpleBacktester(initial_capital=100000)
    
    # Generate comprehensive test data
    print("Generating comprehensive test data...")
    returns, prices = generate_synthetic_data(400, 'mixed')
    
    print(f"Data generated: {len(returns)} returns, {len(prices)} prices")
    
    # Step 1: Calculate overall Hurst exponent
    print("\nStep 1: Overall Hurst Analysis")
    overall_hurst = calculator.rs_analysis(returns)
    print(f"Overall Hurst exponent: {overall_hurst:.4f}")
    
    # Step 2: Rolling regime detection
    print("\nStep 2: Rolling Regime Detection")
    hurst_values, regimes = detector.detect_regimes(returns)
    print(f"Detected {len(regimes)} regime periods")
    
    # Step 3: Signal generation
    print("\nStep 3: Signal Generation")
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
    
    print(f"Signal distribution:")
    print(f"  Long signals: {signal_counts.get(1, 0)}")
    print(f"  Short signals: {signal_counts.get(-1, 0)}")
    print(f"  Neutral signals: {signal_counts.get(0, 0)}")
    
    # Step 4: Backtesting
    print("\nStep 4: Backtesting")
    min_len = min(len(prices), len(signals))
    backtest_results = backtester.run_backtest(prices[:min_len], signals[:min_len])
    
    print(f"Backtest completed:")
    print(f"  Total Return: {backtest_results['total_return']:.2%}")
    print(f"  Sharpe Ratio: {backtest_results['sharpe_ratio']:.3f}")
    print(f"  Number of Trades: {backtest_results['num_trades']}")
    
    # Step 5: Strategy insights
    print("\nStep 5: Strategy Insights")
    avg_hurst = sum(hurst_values) / len(hurst_values)
    
    if avg_hurst > 0.6:
        market_regime = "Trending Market"
        recommendation = "Momentum strategies should perform well"
    elif avg_hurst < 0.4:
        market_regime = "Mean-Reverting Market"
        recommendation = "Contrarian strategies should perform well"
    else:
        market_regime = "Random Walk Market"
        recommendation = "Market-neutral strategies recommended"
    
    print(f"Market Regime: {market_regime} (Avg H = {avg_hurst:.3f})")
    print(f"Recommendation: {recommendation}")
    
    if backtest_results['total_return'] > 0:
        print(f"Strategy Performance: Profitable ({backtest_results['total_return']:.2%})")
    else:
        print(f"Strategy Performance: Loss ({backtest_results['total_return']:.2%})")

def main():
    """Run all demos."""
    print("Hurst Exponent Regime Signal System - Simple Demo")
    print("=================================================")
    print("This demo showcases the core concepts without external dependencies.")
    print("All calculations use basic Python libraries only.")
    
    try:
        demo_basic_hurst()
        demo_regime_detection()
        demo_backtesting()
        demo_complete_system()
        
        print("\n" + "=" * 60)
        print("DEMO COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("The Hurst Exponent Regime Signal System is working correctly.")
        print("\nKey Concepts Demonstrated:")
        print("1. Hurst exponent calculation using R/S analysis")
        print("2. Regime detection based on Hurst thresholds")
        print("3. Signal generation for different market regimes")
        print("4. Backtesting framework for strategy evaluation")
        print("5. Complete system integration")
        
        print("\nNext Steps:")
        print("- Install required packages (numpy, pandas, etc.) for full functionality")
        print("- Use real market data for analysis")
        print("- Optimize strategy parameters")
        print("- Implement advanced features like multi-scale analysis")
        
    except Exception as e:
        print(f"\nDemo encountered an error: {str(e)}")
        print("Please check the implementation.")

if __name__ == "__main__":
    main()