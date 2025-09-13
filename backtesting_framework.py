"""
Backtesting Framework for Hurst Exponent Trading Strategies
==========================================================

Comprehensive backtesting framework for evaluating Hurst exponent-based
trading strategies with performance metrics, risk analysis, and visualization.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class BacktestEngine:
    """
    Backtesting engine for Hurst exponent trading strategies.
    """
    
    def __init__(self, initial_capital=100000, commission=0.001, slippage=0.0005):
        """
        Initialize backtesting engine.
        
        Parameters:
        -----------
        initial_capital : float
            Initial capital for backtesting
        commission : float
            Commission rate per trade
        slippage : float
            Slippage rate per trade
        """
        self.initial_capital = initial_capital
        self.commission = commission
        self.slippage = slippage
        
        self.reset()
    
    def reset(self):
        """Reset backtesting state."""
        self.capital = self.initial_capital
        self.position = 0
        self.trades = []
        self.equity_curve = []
        self.positions = []
        self.returns = []
        
    def run_backtest(self, data, signals, position_sizes=None, benchmark_data=None):
        """
        Run backtest on given data and signals.
        
        Parameters:
        -----------
        data : pd.DataFrame
            OHLC data
        signals : pd.Series
            Trading signals (-1, 0, 1)
        position_sizes : pd.Series, optional
            Position sizes for each signal
        benchmark_data : pd.Series, optional
            Benchmark returns for comparison
            
        Returns:
        --------
        results : dict
            Backtesting results
        """
        self.reset()
        
        if position_sizes is None:
            position_sizes = pd.Series(1.0, index=signals.index)
        
        # Align data
        common_index = data.index.intersection(signals.index)
        data = data.loc[common_index]
        signals = signals.loc[common_index]
        position_sizes = position_sizes.loc[common_index]
        
        for i, (timestamp, row) in enumerate(data.iterrows()):
            signal = signals.loc[timestamp]
            position_size = position_sizes.loc[timestamp]
            price = row['close']
            
            # Calculate new position
            if signal != 0:
                target_position = signal * position_size
                position_change = target_position - self.position
                
                # Execute trade if position change is significant
                if abs(position_change) > 0.01:  # Minimum position change threshold
                    self._execute_trade(timestamp, price, position_change)
            
            # Update portfolio value
            portfolio_value = self.capital + self.position * price
            self.equity_curve.append(portfolio_value)
            self.positions.append(self.position)
            
            # Calculate returns
            if i > 0:
                prev_value = self.equity_curve[-2]
                period_return = (portfolio_value - prev_value) / prev_value
                self.returns.append(period_return)
            else:
                self.returns.append(0)
        
        # Calculate performance metrics
        results = self._calculate_performance_metrics(data, benchmark_data)
        
        return results
    
    def _execute_trade(self, timestamp, price, position_change):
        """Execute a trade."""
        # Apply slippage
        execution_price = price * (1 + self.slippage * np.sign(position_change))
        
        # Calculate trade value
        trade_value = abs(position_change) * execution_price
        
        # Apply commission
        commission_cost = trade_value * self.commission
        
        # Update capital and position
        self.capital -= commission_cost
        self.position += position_change
        
        # Record trade
        trade = {
            'timestamp': timestamp,
            'price': execution_price,
            'position_change': position_change,
            'new_position': self.position,
            'commission': commission_cost,
            'trade_value': trade_value
        }
        self.trades.append(trade)
    
    def _calculate_performance_metrics(self, data, benchmark_data=None):
        """Calculate comprehensive performance metrics."""
        if not self.equity_curve:
            return {}
        
        equity_series = pd.Series(self.equity_curve, index=data.index)
        returns_series = pd.Series(self.returns, index=data.index[1:])
        
        # Basic metrics
        total_return = (equity_series.iloc[-1] - self.initial_capital) / self.initial_capital
        annualized_return = (1 + total_return) ** (252 / len(returns_series)) - 1
        
        # Risk metrics
        volatility = returns_series.std() * np.sqrt(252)
        sharpe_ratio = annualized_return / volatility if volatility > 0 else 0
        
        # Drawdown analysis
        peak = equity_series.expanding().max()
        drawdown = (equity_series - peak) / peak
        max_drawdown = drawdown.min()
        
        # Trade analysis
        num_trades = len(self.trades)
        if num_trades > 0:
            trade_returns = []
            for i in range(1, len(self.trades)):
                prev_trade = self.trades[i-1]
                curr_trade = self.trades[i]
                
                if prev_trade['new_position'] != 0:
                    trade_return = (curr_trade['price'] - prev_trade['price']) / prev_trade['price']
                    trade_return *= prev_trade['new_position']
                    trade_returns.append(trade_return)
            
            win_rate = len([r for r in trade_returns if r > 0]) / len(trade_returns) if trade_returns else 0
            avg_win = np.mean([r for r in trade_returns if r > 0]) if any(r > 0 for r in trade_returns) else 0
            avg_loss = np.mean([r for r in trade_returns if r < 0]) if any(r < 0 for r in trade_returns) else 0
            profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
        else:
            win_rate = 0
            avg_win = 0
            avg_loss = 0
            profit_factor = 0
        
        # Benchmark comparison
        benchmark_metrics = {}
        if benchmark_data is not None:
            benchmark_returns = benchmark_data.pct_change().dropna()
            benchmark_annualized = (1 + benchmark_returns.mean()) ** 252 - 1
            benchmark_volatility = benchmark_returns.std() * np.sqrt(252)
            benchmark_sharpe = benchmark_annualized / benchmark_volatility if benchmark_volatility > 0 else 0
            
            # Alpha and Beta calculation
            common_index = returns_series.index.intersection(benchmark_returns.index)
            if len(common_index) > 1:
                strategy_returns = returns_series.loc[common_index]
                benchmark_returns_aligned = benchmark_returns.loc[common_index]
                
                # Calculate beta
                covariance = np.cov(strategy_returns, benchmark_returns_aligned)[0, 1]
                benchmark_variance = np.var(benchmark_returns_aligned)
                beta = covariance / benchmark_variance if benchmark_variance > 0 else 0
                
                # Calculate alpha
                alpha = annualized_return - (0.02 + beta * (benchmark_annualized - 0.02))  # Assuming 2% risk-free rate
            else:
                beta = 0
                alpha = 0
            
            benchmark_metrics = {
                'benchmark_annualized_return': benchmark_annualized,
                'benchmark_volatility': benchmark_volatility,
                'benchmark_sharpe': benchmark_sharpe,
                'alpha': alpha,
                'beta': beta,
                'excess_return': annualized_return - benchmark_annualized
            }
        
        # Compile results
        results = {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'num_trades': num_trades,
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'equity_curve': equity_series,
            'returns': returns_series,
            'drawdown': drawdown,
            'trades': self.trades,
            **benchmark_metrics
        }
        
        return results


class StrategyOptimizer:
    """
    Optimize strategy parameters using various optimization techniques.
    """
    
    def __init__(self, backtest_engine):
        """
        Initialize strategy optimizer.
        
        Parameters:
        -----------
        backtest_engine : BacktestEngine
            Backtesting engine instance
        """
        self.backtest_engine = backtest_engine
        
    def optimize_parameters(self, data, signal_generator, parameter_ranges, 
                          optimization_metric='sharpe_ratio', n_trials=100):
        """
        Optimize strategy parameters using grid search or random search.
        
        Parameters:
        -----------
        data : pd.DataFrame
            OHLC data
        signal_generator : callable
            Function that generates signals given parameters
        parameter_ranges : dict
            Dictionary of parameter ranges to optimize
        optimization_metric : str
            Metric to optimize ('sharpe_ratio', 'total_return', 'max_drawdown')
        n_trials : int
            Number of optimization trials
            
        Returns:
        --------
        best_params : dict
            Best parameters found
        optimization_results : pd.DataFrame
            Results of all optimization trials
        """
        import itertools
        import random
        
        # Generate parameter combinations
        param_names = list(parameter_ranges.keys())
        param_values = list(parameter_ranges.values())
        
        if n_trials >= len(list(itertools.product(*param_values))):
            # Use grid search
            param_combinations = list(itertools.product(*param_values))
        else:
            # Use random search
            param_combinations = []
            for _ in range(n_trials):
                combination = tuple(random.choice(values) for values in param_values)
                param_combinations.append(combination)
        
        # Run optimization
        results = []
        
        for i, param_combination in enumerate(param_combinations):
            params = dict(zip(param_names, param_combination))
            
            try:
                # Generate signals with current parameters
                signals, position_sizes = signal_generator(data, **params)
                
                # Run backtest
                backtest_results = self.backtest_engine.run_backtest(data, signals, position_sizes)
                
                # Extract optimization metric
                metric_value = backtest_results.get(optimization_metric, 0)
                
                # Store results
                result = params.copy()
                result[optimization_metric] = metric_value
                result.update({
                    'total_return': backtest_results.get('total_return', 0),
                    'volatility': backtest_results.get('volatility', 0),
                    'max_drawdown': backtest_results.get('max_drawdown', 0),
                    'num_trades': backtest_results.get('num_trades', 0)
                })
                
                results.append(result)
                
                if (i + 1) % 10 == 0:
                    print(f"Completed {i + 1}/{len(param_combinations)} optimization trials")
                    
            except Exception as e:
                print(f"Error in optimization trial {i + 1}: {str(e)}")
                continue
        
        # Find best parameters
        results_df = pd.DataFrame(results)
        if not results_df.empty:
            best_idx = results_df[optimization_metric].idxmax()
            best_params = results_df.loc[best_idx, param_names].to_dict()
        else:
            best_params = {}
        
        return best_params, results_df
    
    def walk_forward_analysis(self, data, signal_generator, params, 
                            train_window=252, test_window=63, step_size=21):
        """
        Perform walk-forward analysis for strategy validation.
        
        Parameters:
        -----------
        data : pd.DataFrame
            OHLC data
        signal_generator : callable
            Function that generates signals
        params : dict
            Strategy parameters
        train_window : int
            Training window size
        test_window : int
            Testing window size
        step_size : int
            Step size for rolling windows
            
        Returns:
        --------
        walk_forward_results : pd.DataFrame
            Results of walk-forward analysis
        """
        results = []
        
        for start_idx in range(train_window, len(data) - test_window + 1, step_size):
            # Define windows
            train_end = start_idx
            test_start = start_idx
            test_end = min(start_idx + test_window, len(data))
            
            # Get training and testing data
            train_data = data.iloc[train_end - train_window:train_end]
            test_data = data.iloc[test_start:test_end]
            
            # Generate signals for test period
            signals, position_sizes = signal_generator(test_data, **params)
            
            # Run backtest on test period
            backtest_results = self.backtest_engine.run_backtest(test_data, signals, position_sizes)
            
            # Store results
            result = {
                'train_start': train_data.index[0],
                'train_end': train_data.index[-1],
                'test_start': test_data.index[0],
                'test_end': test_data.index[-1],
                'total_return': backtest_results.get('total_return', 0),
                'sharpe_ratio': backtest_results.get('sharpe_ratio', 0),
                'max_drawdown': backtest_results.get('max_drawdown', 0),
                'num_trades': backtest_results.get('num_trades', 0)
            }
            
            results.append(result)
        
        return pd.DataFrame(results)


class PerformanceAnalyzer:
    """
    Analyze and visualize strategy performance.
    """
    
    def __init__(self):
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    def plot_equity_curve(self, results, benchmark_results=None, title="Strategy Performance"):
        """
        Plot equity curve and drawdown.
        
        Parameters:
        -----------
        results : dict
            Backtesting results
        benchmark_results : dict, optional
            Benchmark results for comparison
        title : str
            Plot title
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        
        # Plot equity curve
        equity_curve = results['equity_curve']
        ax1.plot(equity_curve.index, equity_curve.values, label='Strategy', color=self.colors[0], linewidth=2)
        
        if benchmark_results and 'equity_curve' in benchmark_results:
            benchmark_curve = benchmark_results['equity_curve']
            ax1.plot(benchmark_curve.index, benchmark_curve.values, label='Benchmark', 
                    color=self.colors[1], linewidth=2, alpha=0.7)
        
        ax1.set_ylabel('Portfolio Value')
        ax1.set_title(title)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot drawdown
        drawdown = results['drawdown']
        ax2.fill_between(drawdown.index, drawdown.values, 0, color='red', alpha=0.3)
        ax2.plot(drawdown.index, drawdown.values, color='red', linewidth=1)
        ax2.set_ylabel('Drawdown')
        ax2.set_xlabel('Date')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_returns_distribution(self, results, title="Returns Distribution"):
        """
        Plot returns distribution.
        
        Parameters:
        -----------
        results : dict
            Backtesting results
        title : str
            Plot title
        """
        returns = results['returns']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Histogram
        ax1.hist(returns, bins=50, alpha=0.7, color=self.colors[0], edgecolor='black')
        ax1.axvline(returns.mean(), color='red', linestyle='--', label=f'Mean: {returns.mean():.4f}')
        ax1.set_xlabel('Returns')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Returns Histogram')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Q-Q plot
        stats.probplot(returns, dist="norm", plot=ax2)
        ax2.set_title('Q-Q Plot (Normal Distribution)')
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle(title)
        plt.tight_layout()
        plt.show()
    
    def plot_regime_analysis(self, hurst_series, regimes, signals, title="Regime Analysis"):
        """
        Plot regime analysis results.
        
        Parameters:
        -----------
        hurst_series : pd.Series
            Hurst exponent series
        regimes : pd.Series
            Regime classifications
        signals : pd.Series
            Trading signals
        title : str
            Plot title
        """
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
        
        # Plot Hurst exponent
        ax1.plot(hurst_series.index, hurst_series.values, color=self.colors[0], linewidth=1)
        ax1.axhline(y=0.5, color='black', linestyle='--', alpha=0.5, label='Random Walk (H=0.5)')
        ax1.axhline(y=0.6, color='green', linestyle='--', alpha=0.5, label='Trend Threshold (H=0.6)')
        ax1.axhline(y=0.4, color='red', linestyle='--', alpha=0.5, label='Mean Reversion Threshold (H=0.4)')
        ax1.set_ylabel('Hurst Exponent')
        ax1.set_title(title)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot regimes
        regime_colors = {'trend': 'green', 'mean_reversion': 'red', 'random': 'gray'}
        for regime in regimes.unique():
            mask = regimes == regime
            ax2.scatter(regimes[mask].index, [regime] * mask.sum(), 
                       c=regime_colors.get(regime, 'blue'), alpha=0.6, s=20)
        ax2.set_ylabel('Regime')
        ax2.set_ylim(-0.5, 2.5)
        ax2.set_yticks([0, 1, 2])
        ax2.set_yticklabels(['mean_reversion', 'random', 'trend'])
        ax2.grid(True, alpha=0.3)
        
        # Plot signals
        signal_colors = {1: 'green', -1: 'red', 0: 'gray'}
        for signal in signals.unique():
            mask = signals == signal
            ax3.scatter(signals[mask].index, signals[mask].values, 
                       c=[signal_colors.get(s, 'blue') for s in signals[mask].values], 
                       alpha=0.6, s=20)
        ax3.set_ylabel('Signal')
        ax3.set_xlabel('Date')
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def generate_performance_report(self, results, benchmark_results=None):
        """
        Generate comprehensive performance report.
        
        Parameters:
        -----------
        results : dict
            Backtesting results
        benchmark_results : dict, optional
            Benchmark results for comparison
            
        Returns:
        --------
        report : str
            Formatted performance report
        """
        report = []
        report.append("=" * 60)
        report.append("STRATEGY PERFORMANCE REPORT")
        report.append("=" * 60)
        
        # Basic metrics
        report.append(f"\nBASIC METRICS:")
        report.append(f"Total Return: {results['total_return']:.2%}")
        report.append(f"Annualized Return: {results['annualized_return']:.2%}")
        report.append(f"Volatility: {results['volatility']:.2%}")
        report.append(f"Sharpe Ratio: {results['sharpe_ratio']:.3f}")
        report.append(f"Maximum Drawdown: {results['max_drawdown']:.2%}")
        
        # Trade metrics
        report.append(f"\nTRADE METRICS:")
        report.append(f"Number of Trades: {results['num_trades']}")
        report.append(f"Win Rate: {results['win_rate']:.2%}")
        report.append(f"Average Win: {results['avg_win']:.2%}")
        report.append(f"Average Loss: {results['avg_loss']:.2%}")
        report.append(f"Profit Factor: {results['profit_factor']:.3f}")
        
        # Benchmark comparison
        if benchmark_results:
            report.append(f"\nBENCHMARK COMPARISON:")
            report.append(f"Excess Return: {results.get('excess_return', 0):.2%}")
            report.append(f"Alpha: {results.get('alpha', 0):.3f}")
            report.append(f"Beta: {results.get('beta', 0):.3f}")
            report.append(f"Benchmark Sharpe: {results.get('benchmark_sharpe', 0):.3f}")
        
        report.append("\n" + "=" * 60)
        
        return "\n".join(report)


if __name__ == "__main__":
    # Example usage
    print("Backtesting Framework")
    print("====================")
    
    # Create sample data
    np.random.seed(42)
    n = 1000
    
    # Generate synthetic price data
    returns = np.random.normal(0.0005, 0.02, n)
    prices = 100 * np.exp(np.cumsum(returns))
    
    # Create OHLC data
    data = pd.DataFrame({
        'open': prices * (1 + np.random.normal(0, 0.001, n)),
        'high': prices * (1 + np.abs(np.random.normal(0, 0.005, n))),
        'low': prices * (1 - np.abs(np.random.normal(0, 0.005, n))),
        'close': prices,
        'volume': np.random.randint(1000, 10000, n)
    }, index=pd.date_range('2020-01-01', periods=n, freq='D'))
    
    # Create sample signals
    signals = pd.Series(np.random.choice([-1, 0, 1], n), index=data.index)
    position_sizes = pd.Series(np.random.uniform(0.1, 1.0, n), index=data.index)
    
    # Run backtest
    engine = BacktestEngine(initial_capital=100000)
    results = engine.run_backtest(data, signals, position_sizes)
    
    print("Backtest completed!")
    print(f"Total Return: {results['total_return']:.2%}")
    print(f"Sharpe Ratio: {results['sharpe_ratio']:.3f}")
    print(f"Max Drawdown: {results['max_drawdown']:.2%}")
    print(f"Number of Trades: {results['num_trades']}")
    
    # Generate performance report
    analyzer = PerformanceAnalyzer()
    report = analyzer.generate_performance_report(results)
    print("\n" + report)