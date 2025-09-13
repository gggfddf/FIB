"""
Main Application for Hurst Exponent Regime Signal System
======================================================

Complete application that integrates all components for Hurst exponent analysis,
regime detection, and trading signal generation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Import all modules
from hurst_exponent_system import HurstExponentCalculator, HurstRegimeDetector
from data_fetcher import DataFetcher, MultiTimeframeAnalyzer
from regime_detector import AdvancedRegimeDetector, MultiScaleRegimeDetector, RegimeTransitionDetector
from backtesting_framework import BacktestEngine, StrategyOptimizer, PerformanceAnalyzer
from multi_scale_analyzer import WaveletHurstAnalyzer, FractalDimensionEstimator, HiddenMarkovRegimeDetector, MultiScaleVisualizer

class HurstTradingSystem:
    """
    Complete Hurst exponent trading system.
    """
    
    def __init__(self, initial_capital=100000, commission=0.001, slippage=0.0005):
        """
        Initialize the trading system.
        
        Parameters:
        -----------
        initial_capital : float
            Initial capital for trading
        commission : float
            Commission rate per trade
        slippage : float
            Slippage rate per trade
        """
        self.initial_capital = initial_capital
        self.commission = commission
        self.slippage = slippage
        
        # Initialize components
        self.data_fetcher = DataFetcher()
        self.hurst_calculator = HurstExponentCalculator()
        self.regime_detector = AdvancedRegimeDetector()
        self.backtest_engine = BacktestEngine(initial_capital, commission, slippage)
        self.performance_analyzer = PerformanceAnalyzer()
        self.visualizer = MultiScaleVisualizer()
        
        # Results storage
        self.results = {}
        self.current_data = None
        self.current_signals = None
        
    def analyze_symbol(self, symbol, period="1y", interval="1d", 
                      window_size=100, method='rs', h_up=0.6, h_down=0.4):
        """
        Perform complete analysis for a given symbol.
        
        Parameters:
        -----------
        symbol : str
            Stock symbol to analyze
        period : str
            Period to fetch data
        interval : str
            Data interval
        window_size : int
            Window size for Hurst calculation
        method : str
            Hurst calculation method
        h_up : float
            Upper threshold for trend regime
        h_down : float
            Lower threshold for mean-reversion regime
            
        Returns:
        --------
        results : dict
            Complete analysis results
        """
        print(f"Analyzing {symbol}...")
        
        # Fetch data
        data = self.data_fetcher.fetch_yahoo_data(symbol, period=period, interval=interval)
        if data.empty:
            print(f"No data found for {symbol}")
            return {}
        
        self.current_data = data
        
        # Calculate returns
        returns = self.data_fetcher.prepare_data_for_hurst(data, return_type='log_returns')
        
        # Calculate Hurst exponent using different methods
        hurst_rs = self.hurst_calculator.calculate_hurst(returns, method='rs')
        hurst_dfa = self.hurst_calculator.calculate_hurst(returns, method='dfa')
        hurst_var = self.hurst_calculator.calculate_hurst(returns, method='var')
        hurst_abs = self.hurst_calculator.calculate_hurst(returns, method='abs')
        
        # Advanced regime detection
        self.regime_detector = AdvancedRegimeDetector(
            window_size=window_size, method=method, h_up=h_up, h_down=h_down
        )
        
        hurst_df = self.regime_detector.calculate_rolling_hurst_with_confidence(returns)
        regimes_df = self.regime_detector.detect_regimes_with_confidence(hurst_df)
        smoothed_regimes = self.regime_detector.smooth_regimes(regimes_df)
        signals_df = self.regime_detector.generate_adaptive_signals(smoothed_regimes, returns)
        
        self.current_signals = signals_df
        
        # Multi-scale analysis
        multi_detector = MultiScaleRegimeDetector(scales=[20, 50, 100, 200])
        multi_hurst_df = multi_detector.calculate_multi_scale_hurst(returns)
        consistency_df = multi_detector.detect_scale_consistency(multi_hurst_df)
        multi_signals_df = multi_detector.generate_multi_scale_signals(consistency_df, returns)
        
        # Wavelet analysis
        wavelet_analyzer = WaveletHurstAnalyzer()
        hurst_wavelet = wavelet_analyzer.calculate_wavelet_hurst(returns)
        
        # Fractal dimension
        fractal_estimator = FractalDimensionEstimator()
        box_dim = fractal_estimator.box_counting_dimension(returns)
        corr_dim = fractal_estimator.correlation_dimension(returns)
        
        # HMM regime detection
        hmm_detector = HiddenMarkovRegimeDetector(n_states=2)
        hmm_detector.fit(hurst_df['hurst'])
        hmm_states = hmm_detector.states
        
        # Backtesting
        backtest_results = self.backtest_engine.run_backtest(
            data, signals_df['signal'], signals_df['position_size']
        )
        
        # Compile results
        results = {
            'symbol': symbol,
            'data': data,
            'returns': returns,
            'hurst_methods': {
                'rs': hurst_rs,
                'dfa': hurst_dfa,
                'var': hurst_var,
                'abs': hurst_abs,
                'wavelet': hurst_wavelet
            },
            'fractal_dimensions': {
                'box_counting': box_dim,
                'correlation': corr_dim
            },
            'regime_analysis': {
                'hurst_series': hurst_df,
                'regimes': smoothed_regimes,
                'signals': signals_df
            },
            'multi_scale_analysis': {
                'multi_hurst': multi_hurst_df,
                'consistency': consistency_df,
                'multi_signals': multi_signals_df
            },
            'hmm_analysis': {
                'states': hmm_states,
                'model': hmm_detector
            },
            'backtest_results': backtest_results,
            'data_summary': self.data_fetcher.get_data_summary(data)
        }
        
        self.results[symbol] = results
        
        print(f"Analysis completed for {symbol}")
        print(f"R/S Hurst: {hurst_rs:.4f}")
        print(f"DFA Hurst: {hurst_dfa:.4f}")
        print(f"Total Return: {backtest_results.get('total_return', 0):.2%}")
        print(f"Sharpe Ratio: {backtest_results.get('sharpe_ratio', 0):.3f}")
        
        return results
    
    def analyze_indian_market(self, symbols=None, period="6mo", interval="1d"):
        """
        Analyze multiple Indian stocks.
        
        Parameters:
        -----------
        symbols : list, optional
            List of symbols to analyze
        period : str
            Period to fetch data
        interval : str
            Data interval
            
        Returns:
        --------
        market_results : dict
            Results for all analyzed symbols
        """
        if symbols is None:
            symbols = self.data_fetcher.get_sample_indian_stocks()
        
        print(f"Analyzing Indian market with {len(symbols)} symbols...")
        
        market_results = {}
        
        for symbol in symbols:
            try:
                results = self.analyze_symbol(symbol, period=period, interval=interval)
                if results:
                    market_results[symbol] = results
            except Exception as e:
                print(f"Error analyzing {symbol}: {str(e)}")
                continue
        
        # Market-wide analysis
        if market_results:
            self._analyze_market_wide_results(market_results)
        
        return market_results
    
    def _analyze_market_wide_results(self, market_results):
        """Analyze results across the entire market."""
        print("\n" + "="*60)
        print("MARKET-WIDE ANALYSIS")
        print("="*60)
        
        # Collect metrics
        hurst_rs_values = []
        hurst_dfa_values = []
        total_returns = []
        sharpe_ratios = []
        max_drawdowns = []
        
        for symbol, results in market_results.items():
            hurst_rs_values.append(results['hurst_methods']['rs'])
            hurst_dfa_values.append(results['hurst_methods']['dfa'])
            total_returns.append(results['backtest_results'].get('total_return', 0))
            sharpe_ratios.append(results['backtest_results'].get('sharpe_ratio', 0))
            max_drawdowns.append(results['backtest_results'].get('max_drawdown', 0))
        
        # Calculate market statistics
        market_stats = {
            'num_symbols': len(market_results),
            'avg_hurst_rs': np.mean(hurst_rs_values),
            'std_hurst_rs': np.std(hurst_rs_values),
            'avg_hurst_dfa': np.mean(hurst_dfa_values),
            'std_hurst_dfa': np.std(hurst_dfa_values),
            'avg_return': np.mean(total_returns),
            'std_return': np.std(total_returns),
            'avg_sharpe': np.mean(sharpe_ratios),
            'std_sharpe': np.std(sharpe_ratios),
            'avg_drawdown': np.mean(max_drawdowns),
            'std_drawdown': np.std(max_drawdowns)
        }
        
        print(f"Number of symbols analyzed: {market_stats['num_symbols']}")
        print(f"Average R/S Hurst: {market_stats['avg_hurst_rs']:.4f} ± {market_stats['std_hurst_rs']:.4f}")
        print(f"Average DFA Hurst: {market_stats['avg_hurst_dfa']:.4f} ± {market_stats['std_hurst_dfa']:.4f}")
        print(f"Average Return: {market_stats['avg_return']:.2%} ± {market_stats['std_return']:.2%}")
        print(f"Average Sharpe: {market_stats['avg_sharpe']:.3f} ± {market_stats['std_sharpe']:.3f}")
        print(f"Average Max Drawdown: {market_stats['avg_drawdown']:.2%} ± {market_stats['std_drawdown']:.2%}")
        
        # Find best and worst performers
        best_return_idx = np.argmax(total_returns)
        worst_return_idx = np.argmin(total_returns)
        best_sharpe_idx = np.argmax(sharpe_ratios)
        worst_sharpe_idx = np.argmin(sharpe_ratios)
        
        symbols = list(market_results.keys())
        
        print(f"\nBest Return: {symbols[best_return_idx]} ({total_returns[best_return_idx]:.2%})")
        print(f"Worst Return: {symbols[worst_return_idx]} ({total_returns[worst_return_idx]:.2%})")
        print(f"Best Sharpe: {symbols[best_sharpe_idx]} ({sharpe_ratios[best_sharpe_idx]:.3f})")
        print(f"Worst Sharpe: {symbols[worst_sharpe_idx]} ({sharpe_ratios[worst_sharpe_idx]:.3f})")
        
        # Regime analysis
        trend_count = sum(1 for h in hurst_rs_values if h > 0.6)
        mean_reversion_count = sum(1 for h in hurst_rs_values if h < 0.4)
        random_count = len(hurst_rs_values) - trend_count - mean_reversion_count
        
        print(f"\nRegime Distribution:")
        print(f"Trend (H > 0.6): {trend_count} ({trend_count/len(hurst_rs_values):.1%})")
        print(f"Mean Reversion (H < 0.4): {mean_reversion_count} ({mean_reversion_count/len(hurst_rs_values):.1%})")
        print(f"Random (0.4 ≤ H ≤ 0.6): {random_count} ({random_count/len(hurst_rs_values):.1%})")
    
    def optimize_strategy(self, symbol, parameter_ranges, optimization_metric='sharpe_ratio', n_trials=50):
        """
        Optimize strategy parameters for a given symbol.
        
        Parameters:
        -----------
        symbol : str
            Symbol to optimize
        parameter_ranges : dict
            Parameter ranges for optimization
        optimization_metric : str
            Metric to optimize
        n_trials : int
            Number of optimization trials
            
        Returns:
        --------
        best_params : dict
            Best parameters found
        optimization_results : pd.DataFrame
            All optimization results
        """
        if symbol not in self.results:
            print(f"Symbol {symbol} not found in results. Please run analysis first.")
            return {}, pd.DataFrame()
        
        data = self.results[symbol]['data']
        
        def signal_generator(data, **params):
            """Generate signals with given parameters."""
            returns = self.data_fetcher.prepare_data_for_hurst(data, return_type='log_returns')
            
            detector = AdvancedRegimeDetector(
                window_size=params.get('window_size', 100),
                method=params.get('method', 'rs'),
                h_up=params.get('h_up', 0.6),
                h_down=params.get('h_down', 0.4)
            )
            
            hurst_df = detector.calculate_rolling_hurst_with_confidence(returns)
            regimes_df = detector.detect_regimes_with_confidence(hurst_df)
            smoothed_regimes = detector.smooth_regimes(regimes_df)
            signals_df = detector.generate_adaptive_signals(smoothed_regimes, returns)
            
            return signals_df['signal'], signals_df['position_size']
        
        optimizer = StrategyOptimizer(self.backtest_engine)
        best_params, optimization_results = optimizer.optimize_parameters(
            data, signal_generator, parameter_ranges, optimization_metric, n_trials
        )
        
        print(f"Optimization completed for {symbol}")
        print(f"Best parameters: {best_params}")
        print(f"Best {optimization_metric}: {optimization_results[optimization_metric].max():.4f}")
        
        return best_params, optimization_results
    
    def generate_report(self, symbol):
        """
        Generate comprehensive report for a symbol.
        
        Parameters:
        -----------
        symbol : str
            Symbol to generate report for
            
        Returns:
        --------
        report : str
            Formatted report
        """
        if symbol not in self.results:
            return f"No results found for {symbol}"
        
        results = self.results[symbol]
        
        report = []
        report.append("=" * 80)
        report.append(f"HURST EXPONENT ANALYSIS REPORT - {symbol}")
        report.append("=" * 80)
        
        # Data summary
        data_summary = results['data_summary']
        report.append(f"\nDATA SUMMARY:")
        report.append(f"Period: {data_summary['start_date']} to {data_summary['end_date']}")
        report.append(f"Total Periods: {data_summary['total_periods']}")
        report.append(f"Mean Return: {data_summary['mean_return']:.4f}")
        report.append(f"Volatility: {data_summary['volatility']:.2%}")
        report.append(f"Sharpe Ratio: {data_summary['sharpe_ratio']:.3f}")
        report.append(f"Max Drawdown: {data_summary['max_drawdown']:.2%}")
        
        # Hurst exponent analysis
        hurst_methods = results['hurst_methods']
        report.append(f"\nHURST EXPONENT ANALYSIS:")
        report.append(f"R/S Analysis: {hurst_methods['rs']:.4f}")
        report.append(f"DFA Analysis: {hurst_methods['dfa']:.4f}")
        report.append(f"Variance Method: {hurst_methods['var']:.4f}")
        report.append(f"Absolute Moment: {hurst_methods['abs']:.4f}")
        report.append(f"Wavelet Analysis: {hurst_methods['wavelet']:.4f}")
        
        # Fractal dimensions
        fractal_dims = results['fractal_dimensions']
        report.append(f"\nFRACTAL DIMENSIONS:")
        report.append(f"Box-counting: {fractal_dims['box_counting']:.4f}")
        report.append(f"Correlation: {fractal_dims['correlation']:.4f}")
        
        # Regime analysis
        regime_analysis = results['regime_analysis']
        regimes = regime_analysis['regimes']
        report.append(f"\nREGIME ANALYSIS:")
        report.append(f"Trend Regime: {(regimes['regime'] == 'trend').sum()} periods")
        report.append(f"Mean Reversion Regime: {(regimes['regime'] == 'mean_reversion').sum()} periods")
        report.append(f"Random Regime: {(regimes['regime'] == 'random').sum()} periods")
        report.append(f"Average Confidence: {regimes['confidence'].mean():.3f}")
        
        # Backtest results
        backtest_results = results['backtest_results']
        report.append(f"\nBACKTEST RESULTS:")
        report.append(f"Total Return: {backtest_results.get('total_return', 0):.2%}")
        report.append(f"Annualized Return: {backtest_results.get('annualized_return', 0):.2%}")
        report.append(f"Volatility: {backtest_results.get('volatility', 0):.2%}")
        report.append(f"Sharpe Ratio: {backtest_results.get('sharpe_ratio', 0):.3f}")
        report.append(f"Maximum Drawdown: {backtest_results.get('max_drawdown', 0):.2%}")
        report.append(f"Number of Trades: {backtest_results.get('num_trades', 0)}")
        report.append(f"Win Rate: {backtest_results.get('win_rate', 0):.2%}")
        report.append(f"Profit Factor: {backtest_results.get('profit_factor', 0):.3f}")
        
        report.append("\n" + "=" * 80)
        
        return "\n".join(report)
    
    def plot_analysis(self, symbol, save_plots=False):
        """
        Plot comprehensive analysis for a symbol.
        
        Parameters:
        -----------
        symbol : str
            Symbol to plot
        save_plots : bool
            Whether to save plots to files
        """
        if symbol not in self.results:
            print(f"No results found for {symbol}")
            return
        
        results = self.results[symbol]
        
        # Create figure with subplots
        fig = plt.figure(figsize=(20, 16))
        
        # 1. Price and Hurst exponent
        ax1 = plt.subplot(4, 2, 1)
        data = results['data']
        hurst_series = results['regime_analysis']['hurst_series']['hurst']
        
        ax1_twin = ax1.twinx()
        ax1.plot(data.index, data['close'], label='Price', color='blue', linewidth=1)
        ax1_twin.plot(hurst_series.index, hurst_series.values, label='Hurst Exponent', color='red', linewidth=1)
        ax1_twin.axhline(y=0.5, color='black', linestyle='--', alpha=0.5)
        ax1_twin.axhline(y=0.6, color='green', linestyle='--', alpha=0.5)
        ax1_twin.axhline(y=0.4, color='red', linestyle='--', alpha=0.5)
        ax1.set_title(f'{symbol} - Price and Hurst Exponent')
        ax1.set_ylabel('Price')
        ax1_twin.set_ylabel('Hurst Exponent')
        ax1.legend(loc='upper left')
        ax1_twin.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        
        # 2. Regime classification
        ax2 = plt.subplot(4, 2, 2)
        regimes = results['regime_analysis']['regimes']
        regime_colors = {'trend': 'green', 'mean_reversion': 'red', 'random': 'gray'}
        
        for regime in regimes['regime'].unique():
            mask = regimes['regime'] == regime
            ax2.scatter(regimes[mask].index, [regime] * mask.sum(), 
                       c=regime_colors.get(regime, 'blue'), alpha=0.6, s=20)
        ax2.set_ylabel('Regime')
        ax2.set_ylim(-0.5, 2.5)
        ax2.set_yticks([0, 1, 2])
        ax2.set_yticklabels(['mean_reversion', 'random', 'trend'])
        ax2.set_title('Regime Classification')
        ax2.grid(True, alpha=0.3)
        
        # 3. Trading signals
        ax3 = plt.subplot(4, 2, 3)
        signals = results['regime_analysis']['signals']['signal']
        signal_colors = {1: 'green', -1: 'red', 0: 'gray'}
        
        for signal in signals.unique():
            mask = signals == signal
            ax3.scatter(signals[mask].index, signals[mask].values, 
                       c=[signal_colors.get(s, 'blue') for s in signals[mask].values], 
                       alpha=0.6, s=20)
        ax3.set_ylabel('Signal')
        ax3.set_title('Trading Signals')
        ax3.grid(True, alpha=0.3)
        
        # 4. Equity curve
        ax4 = plt.subplot(4, 2, 4)
        equity_curve = results['backtest_results']['equity_curve']
        ax4.plot(equity_curve.index, equity_curve.values, color='blue', linewidth=2)
        ax4.set_ylabel('Portfolio Value')
        ax4.set_title('Equity Curve')
        ax4.grid(True, alpha=0.3)
        
        # 5. Drawdown
        ax5 = plt.subplot(4, 2, 5)
        drawdown = results['backtest_results']['drawdown']
        ax5.fill_between(drawdown.index, drawdown.values, 0, color='red', alpha=0.3)
        ax5.plot(drawdown.index, drawdown.values, color='red', linewidth=1)
        ax5.set_ylabel('Drawdown')
        ax5.set_title('Drawdown')
        ax5.grid(True, alpha=0.3)
        
        # 6. Returns distribution
        ax6 = plt.subplot(4, 2, 6)
        returns = results['backtest_results']['returns']
        ax6.hist(returns, bins=50, alpha=0.7, color='blue', edgecolor='black')
        ax6.axvline(returns.mean(), color='red', linestyle='--', label=f'Mean: {returns.mean():.4f}')
        ax6.set_xlabel('Returns')
        ax6.set_ylabel('Frequency')
        ax6.set_title('Returns Distribution')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        # 7. Multi-scale Hurst
        ax7 = plt.subplot(4, 2, 7)
        multi_hurst = results['multi_scale_analysis']['multi_hurst']
        for col in multi_hurst.columns:
            if col.startswith('hurst_'):
                ax7.plot(multi_hurst.index, multi_hurst[col], label=col, alpha=0.7)
        ax7.axhline(y=0.5, color='black', linestyle='--', alpha=0.5)
        ax7.set_ylabel('Hurst Exponent')
        ax7.set_title('Multi-Scale Hurst Exponent')
        ax7.legend()
        ax7.grid(True, alpha=0.3)
        
        # 8. HMM states
        ax8 = plt.subplot(4, 2, 8)
        hmm_states = results['hmm_analysis']['states']
        state_colors = ['blue', 'red', 'green', 'orange']
        for state in np.unique(hmm_states):
            mask = hmm_states == state
            ax8.scatter(hurst_series.index[mask], hmm_states[mask], 
                       c=state_colors[state % len(state_colors)], alpha=0.6, s=20, label=f'State {state}')
        ax8.set_ylabel('HMM State')
        ax8.set_title('HMM Regime Detection')
        ax8.legend()
        ax8.grid(True, alpha=0.3)
        
        plt.suptitle(f'Comprehensive Analysis - {symbol}', fontsize=16)
        plt.tight_layout()
        
        if save_plots:
            plt.savefig(f'{symbol}_analysis.png', dpi=300, bbox_inches='tight')
            print(f"Plot saved as {symbol}_analysis.png")
        
        plt.show()


def main():
    """
    Main function to demonstrate the Hurst exponent trading system.
    """
    print("Hurst Exponent Regime Signal System")
    print("===================================")
    
    # Initialize system
    system = HurstTradingSystem(initial_capital=100000)
    
    # Example 1: Analyze a single symbol
    print("\n1. Analyzing Nifty 50...")
    nifty_results = system.analyze_symbol('^NSEI', period="1y", interval="1d")
    
    if nifty_results:
        # Generate report
        report = system.generate_report('^NSEI')
        print("\n" + report)
        
        # Plot analysis
        system.plot_analysis('^NSEI')
    
    # Example 2: Analyze Indian market
    print("\n2. Analyzing Indian market...")
    indian_symbols = ['RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS']
    market_results = system.analyze_indian_market(symbols=indian_symbols, period="6mo")
    
    # Example 3: Optimize strategy
    if '^NSEI' in system.results:
        print("\n3. Optimizing strategy for Nifty 50...")
        parameter_ranges = {
            'window_size': [50, 100, 200],
            'h_up': [0.55, 0.6, 0.65],
            'h_down': [0.35, 0.4, 0.45]
        }
        
        best_params, opt_results = system.optimize_strategy(
            '^NSEI', parameter_ranges, optimization_metric='sharpe_ratio', n_trials=20
        )
        
        if not opt_results.empty:
            print(f"Best parameters: {best_params}")
            print(f"Best Sharpe ratio: {opt_results['sharpe_ratio'].max():.3f}")
    
    print("\nAnalysis completed!")


if __name__ == "__main__":
    main()