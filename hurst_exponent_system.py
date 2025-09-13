"""
Hurst Exponent Regime Signal System
==================================

A comprehensive system for calculating Hurst exponents and generating trading signals
based on market regime detection. Supports multiple calculation methods including
R/S analysis and Detrended Fluctuation Analysis (DFA).

Core Features:
- Multiple Hurst exponent calculation methods
- Sliding window analysis for regime detection
- Signal generation based on threshold crossings
- Multi-scale analysis capabilities
- Backtesting framework
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import curve_fit
import warnings
warnings.filterwarnings('ignore')

class HurstExponentCalculator:
    """
    Calculate Hurst exponent using various methods including R/S analysis and DFA.
    """
    
    def __init__(self):
        self.methods = ['rs', 'dfa', 'var', 'abs']
    
    def rs_analysis(self, returns, min_lag=2, max_lag=None):
        """
        Rescaled Range (R/S) Analysis for Hurst exponent calculation.
        
        Parameters:
        -----------
        returns : array-like
            Time series of returns
        min_lag : int
            Minimum lag for R/S calculation
        max_lag : int, optional
            Maximum lag (default: len(returns)//4)
            
        Returns:
        --------
        hurst : float
            Hurst exponent
        """
        returns = np.array(returns)
        n = len(returns)
        
        if max_lag is None:
            max_lag = n // 4
        
        lags = np.logspace(np.log10(min_lag), np.log10(max_lag), 20, dtype=int)
        lags = np.unique(lags)
        
        rs_values = []
        
        for lag in lags:
            if lag >= n:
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
        log_lags = np.log(lags[:len(rs_values)])
        log_rs = np.log(rs_values)
        
        # Linear regression
        slope, intercept, r_value, p_value, std_err = stats.linregress(log_lags, log_rs)
        
        return slope
    
    def _calculate_rs(self, returns, lag):
        """Calculate R/S statistic for a given lag."""
        n = len(returns)
        if lag >= n:
            return 0
        
        # Calculate mean return
        mean_return = np.mean(returns)
        
        # Calculate deviations from mean
        deviations = returns - mean_return
        
        # Calculate cumulative deviations
        cumulative_deviations = np.cumsum(deviations)
        
        # Calculate range
        range_val = np.max(cumulative_deviations) - np.min(cumulative_deviations)
        
        # Calculate standard deviation
        std_dev = np.std(returns, ddof=1)
        
        if std_dev == 0:
            return 0
        
        # R/S statistic
        rs = range_val / std_dev
        
        return rs
    
    def dfa_analysis(self, returns, min_scale=4, max_scale=None):
        """
        Detrended Fluctuation Analysis (DFA) for Hurst exponent calculation.
        
        Parameters:
        -----------
        returns : array-like
            Time series of returns
        min_scale : int
            Minimum scale for DFA
        max_scale : int, optional
            Maximum scale (default: len(returns)//4)
            
        Returns:
        --------
        hurst : float
            Hurst exponent
        """
        returns = np.array(returns)
        n = len(returns)
        
        if max_scale is None:
            max_scale = n // 4
        
        # Create scales
        scales = np.logspace(np.log10(min_scale), np.log10(max_scale), 20, dtype=int)
        scales = np.unique(scales)
        
        fluctuations = []
        
        for scale in scales:
            if scale >= n:
                continue
                
            # Calculate fluctuation for this scale
            fluctuation = self._calculate_dfa_fluctuation(returns, scale)
            if fluctuation > 0:
                fluctuations.append(fluctuation)
            else:
                scales = scales[:-1]  # Remove this scale if fluctuation is invalid
        
        if len(fluctuations) < 3:
            return 0.5  # Return neutral value if insufficient data
        
        # Fit power law: log(F) = H * log(scale) + C
        log_scales = np.log(scales[:len(fluctuations)])
        log_fluctuations = np.log(fluctuations)
        
        # Linear regression
        slope, intercept, r_value, p_value, std_err = stats.linregress(log_scales, log_fluctuations)
        
        return slope
    
    def _calculate_dfa_fluctuation(self, returns, scale):
        """Calculate DFA fluctuation for a given scale."""
        n = len(returns)
        if scale >= n:
            return 0
        
        # Integrate the series
        integrated = np.cumsum(returns - np.mean(returns))
        
        # Divide into segments
        n_segments = n // scale
        if n_segments < 2:
            return 0
        
        fluctuations = []
        
        for i in range(n_segments):
            start = i * scale
            end = start + scale
            
            segment = integrated[start:end]
            
            # Fit polynomial trend (usually linear)
            x = np.arange(len(segment))
            coeffs = np.polyfit(x, segment, 1)
            trend = np.polyval(coeffs, x)
            
            # Calculate fluctuation
            fluctuation = np.mean((segment - trend) ** 2)
            fluctuations.append(fluctuation)
        
        # Average fluctuation
        avg_fluctuation = np.sqrt(np.mean(fluctuations))
        
        return avg_fluctuation
    
    def variance_method(self, returns, max_lag=None):
        """
        Variance method for Hurst exponent calculation.
        
        Parameters:
        -----------
        returns : array-like
            Time series of returns
        max_lag : int, optional
            Maximum lag (default: len(returns)//4)
            
        Returns:
        --------
        hurst : float
            Hurst exponent
        """
        returns = np.array(returns)
        n = len(returns)
        
        if max_lag is None:
            max_lag = n // 4
        
        lags = np.logspace(np.log10(2), np.log10(max_lag), 20, dtype=int)
        lags = np.unique(lags)
        
        variances = []
        
        for lag in lags:
            if lag >= n:
                continue
                
            # Calculate aggregated series
            aggregated = []
            for i in range(0, n - lag + 1, lag):
                segment = returns[i:i + lag]
                aggregated.append(np.sum(segment))
            
            if len(aggregated) > 1:
                variance = np.var(aggregated, ddof=1)
                if variance > 0:
                    variances.append(variance)
            else:
                lags = lags[:-1]
        
        if len(variances) < 3:
            return 0.5
        
        # Fit power law: log(Var) = (2H - 1) * log(lag) + C
        log_lags = np.log(lags[:len(variances)])
        log_variances = np.log(variances)
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(log_lags, log_variances)
        
        # Convert slope to Hurst exponent
        hurst = (slope + 1) / 2
        
        return hurst
    
    def absolute_moment_method(self, returns, max_lag=None):
        """
        Absolute moment method for Hurst exponent calculation.
        
        Parameters:
        -----------
        returns : array-like
            Time series of returns
        max_lag : int, optional
            Maximum lag (default: len(returns)//4)
            
        Returns:
        --------
        hurst : float
            Hurst exponent
        """
        returns = np.array(returns)
        n = len(returns)
        
        if max_lag is None:
            max_lag = n // 4
        
        lags = np.logspace(np.log10(2), np.log10(max_lag), 20, dtype=int)
        lags = np.unique(lags)
        
        moments = []
        
        for lag in lags:
            if lag >= n:
                continue
                
            # Calculate aggregated series
            aggregated = []
            for i in range(0, n - lag + 1, lag):
                segment = returns[i:i + lag]
                aggregated.append(np.sum(segment))
            
            if len(aggregated) > 1:
                moment = np.mean(np.abs(aggregated))
                if moment > 0:
                    moments.append(moment)
            else:
                lags = lags[:-1]
        
        if len(moments) < 3:
            return 0.5
        
        # Fit power law: log(Moment) = H * log(lag) + C
        log_lags = np.log(lags[:len(moments)])
        log_moments = np.log(moments)
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(log_lags, log_moments)
        
        return slope
    
    def calculate_hurst(self, returns, method='rs', **kwargs):
        """
        Calculate Hurst exponent using specified method.
        
        Parameters:
        -----------
        returns : array-like
            Time series of returns
        method : str
            Method to use ('rs', 'dfa', 'var', 'abs')
        **kwargs : dict
            Additional parameters for the specific method
            
        Returns:
        --------
        hurst : float
            Hurst exponent
        """
        if method == 'rs':
            return self.rs_analysis(returns, **kwargs)
        elif method == 'dfa':
            return self.dfa_analysis(returns, **kwargs)
        elif method == 'var':
            return self.variance_method(returns, **kwargs)
        elif method == 'abs':
            return self.absolute_moment_method(returns, **kwargs)
        else:
            raise ValueError(f"Unknown method: {method}. Available methods: {self.methods}")


class HurstRegimeDetector:
    """
    Detect market regimes using Hurst exponent analysis.
    """
    
    def __init__(self, window_size=100, method='rs', h_up=0.6, h_down=0.4):
        """
        Initialize the regime detector.
        
        Parameters:
        -----------
        window_size : int
            Size of sliding window for Hurst calculation
        method : str
            Method for Hurst calculation
        h_up : float
            Upper threshold for trend regime
        h_down : float
            Lower threshold for mean-reversion regime
        """
        self.window_size = window_size
        self.method = method
        self.h_up = h_up
        self.h_down = h_down
        self.calculator = HurstExponentCalculator()
        
    def calculate_rolling_hurst(self, returns):
        """
        Calculate rolling Hurst exponent.
        
        Parameters:
        -----------
        returns : array-like
            Time series of returns
            
        Returns:
        --------
        hurst_series : pd.Series
            Rolling Hurst exponent values
        """
        returns = pd.Series(returns)
        hurst_values = []
        
        for i in range(self.window_size, len(returns) + 1):
            window_returns = returns.iloc[i - self.window_size:i]
            hurst = self.calculator.calculate_hurst(window_returns, method=self.method)
            hurst_values.append(hurst)
        
        # Create series with proper index
        hurst_series = pd.Series(hurst_values, index=returns.index[self.window_size - 1:])
        
        return hurst_series
    
    def detect_regimes(self, hurst_series):
        """
        Detect market regimes based on Hurst exponent thresholds.
        
        Parameters:
        -----------
        hurst_series : pd.Series
            Series of Hurst exponent values
            
        Returns:
        --------
        regimes : pd.Series
            Regime classification ('trend', 'mean_reversion', 'random')
        """
        regimes = pd.Series(index=hurst_series.index, dtype='object')
        
        for i, hurst in hurst_series.items():
            if hurst > self.h_up:
                regimes[i] = 'trend'
            elif hurst < self.h_down:
                regimes[i] = 'mean_reversion'
            else:
                regimes[i] = 'random'
        
        return regimes
    
    def generate_signals(self, hurst_series, returns):
        """
        Generate trading signals based on Hurst exponent and regime detection.
        
        Parameters:
        -----------
        hurst_series : pd.Series
            Series of Hurst exponent values
        returns : pd.Series
            Series of returns
            
        Returns:
        --------
        signals : pd.Series
            Trading signals (1: long, -1: short, 0: neutral)
        """
        regimes = self.detect_regimes(hurst_series)
        signals = pd.Series(0, index=hurst_series.index)
        
        for i in hurst_series.index:
            regime = regimes[i]
            recent_return = returns.iloc[-1] if len(returns) > 0 else 0
            
            if regime == 'trend':
                # Momentum strategy: follow the trend
                signals[i] = 1 if recent_return > 0 else -1
            elif regime == 'mean_reversion':
                # Contrarian strategy: bet against the trend
                signals[i] = -1 if recent_return > 0 else 1
            else:
                # Random walk: no signal
                signals[i] = 0
        
        return signals


if __name__ == "__main__":
    # Example usage
    print("Hurst Exponent Regime Signal System")
    print("===================================")
    
    # Create sample data
    np.random.seed(42)
    n = 1000
    
    # Generate synthetic data with different regimes
    trend_data = np.cumsum(np.random.normal(0.001, 0.02, n//3))
    mean_reversion_data = np.zeros(n//3)
    for i in range(1, n//3):
        mean_reversion_data[i] = 0.9 * mean_reversion_data[i-1] + np.random.normal(0, 0.02)
    
    random_data = np.cumsum(np.random.normal(0, 0.02, n//3))
    
    # Combine data
    combined_data = np.concatenate([trend_data, mean_reversion_data, random_data])
    returns = np.diff(combined_data)
    
    # Test Hurst calculation
    calculator = HurstExponentCalculator()
    hurst_rs = calculator.calculate_hurst(returns, method='rs')
    hurst_dfa = calculator.calculate_hurst(returns, method='dfa')
    
    print(f"R/S Analysis Hurst Exponent: {hurst_rs:.4f}")
    print(f"DFA Analysis Hurst Exponent: {hurst_dfa:.4f}")
    
    # Test regime detection
    detector = HurstRegimeDetector(window_size=50)
    hurst_series = detector.calculate_rolling_hurst(returns)
    regimes = detector.detect_regimes(hurst_series)
    signals = detector.generate_signals(hurst_series, pd.Series(returns))
    
    print(f"\nRegime Distribution:")
    print(regimes.value_counts())
    
    print(f"\nSignal Distribution:")
    print(signals.value_counts())