"""
Regime Detection and Signal Generation System
============================================

Advanced regime detection using Hurst exponent analysis with sliding windows,
multi-scale analysis, and sophisticated signal generation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.signal import find_peaks
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

from hurst_exponent_system import HurstExponentCalculator, HurstRegimeDetector

class AdvancedRegimeDetector:
    """
    Advanced regime detection with multiple analysis methods.
    """
    
    def __init__(self, window_size=100, method='rs', h_up=0.6, h_down=0.4, 
                 confidence_threshold=0.7, min_regime_duration=5):
        """
        Initialize the advanced regime detector.
        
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
        confidence_threshold : float
            Minimum confidence for regime classification
        min_regime_duration : int
            Minimum duration for a regime to be considered valid
        """
        self.window_size = window_size
        self.method = method
        self.h_up = h_up
        self.h_down = h_down
        self.confidence_threshold = confidence_threshold
        self.min_regime_duration = min_regime_duration
        
        self.calculator = HurstExponentCalculator()
        self.regime_history = []
        self.signal_history = []
        
    def calculate_rolling_hurst_with_confidence(self, returns):
        """
        Calculate rolling Hurst exponent with confidence intervals.
        
        Parameters:
        -----------
        returns : pd.Series
            Time series of returns
            
        Returns:
        --------
        hurst_df : pd.DataFrame
            DataFrame with Hurst values and confidence intervals
        """
        returns = pd.Series(returns)
        hurst_values = []
        confidence_intervals = []
        
        for i in range(self.window_size, len(returns) + 1):
            window_returns = returns.iloc[i - self.window_size:i]
            
            # Calculate Hurst exponent
            hurst = self.calculator.calculate_hurst(window_returns, method=self.method)
            
            # Calculate confidence interval using bootstrap
            confidence = self._calculate_confidence_interval(window_returns, method=self.method)
            
            hurst_values.append(hurst)
            confidence_intervals.append(confidence)
        
        # Create DataFrame
        hurst_df = pd.DataFrame({
            'hurst': hurst_values,
            'confidence_lower': [ci[0] for ci in confidence_intervals],
            'confidence_upper': [ci[1] for ci in confidence_intervals],
            'confidence_width': [ci[1] - ci[0] for ci in confidence_intervals]
        }, index=returns.index[self.window_size - 1:])
        
        return hurst_df
    
    def _calculate_confidence_interval(self, returns, method='rs', n_bootstrap=100, alpha=0.05):
        """Calculate confidence interval using bootstrap method."""
        hurst_values = []
        
        for _ in range(n_bootstrap):
            # Bootstrap sample
            bootstrap_sample = np.random.choice(returns, size=len(returns), replace=True)
            hurst = self.calculator.calculate_hurst(bootstrap_sample, method=method)
            hurst_values.append(hurst)
        
        # Calculate confidence interval
        lower = np.percentile(hurst_values, (alpha/2) * 100)
        upper = np.percentile(hurst_values, (1 - alpha/2) * 100)
        
        return (lower, upper)
    
    def detect_regimes_with_confidence(self, hurst_df):
        """
        Detect regimes with confidence-based filtering.
        
        Parameters:
        -----------
        hurst_df : pd.DataFrame
            DataFrame with Hurst values and confidence intervals
            
        Returns:
        --------
        regimes_df : pd.DataFrame
            DataFrame with regime classifications and confidence
        """
        regimes = []
        confidences = []
        
        for i, row in hurst_df.iterrows():
            hurst = row['hurst']
            conf_lower = row['confidence_lower']
            conf_upper = row['confidence_upper']
            conf_width = row['confidence_width']
            
            # Calculate confidence in regime classification
            if hurst > self.h_up:
                regime = 'trend'
                confidence = min(1.0, (hurst - self.h_up) / (1.0 - self.h_up))
            elif hurst < self.h_down:
                regime = 'mean_reversion'
                confidence = min(1.0, (self.h_down - hurst) / self.h_down)
            else:
                regime = 'random'
                confidence = 1.0 - abs(hurst - 0.5) / 0.5
            
            # Adjust confidence based on confidence interval width
            confidence *= (1.0 - min(0.5, conf_width))
            
            regimes.append(regime)
            confidences.append(confidence)
        
        regimes_df = hurst_df.copy()
        regimes_df['regime'] = regimes
        regimes_df['confidence'] = confidences
        
        return regimes_df
    
    def smooth_regimes(self, regimes_df):
        """
        Smooth regime transitions to avoid noise.
        
        Parameters:
        -----------
        regimes_df : pd.DataFrame
            DataFrame with regime classifications
            
        Returns:
        --------
        smoothed_df : pd.DataFrame
            DataFrame with smoothed regimes
        """
        smoothed_df = regimes_df.copy()
        
        # Apply minimum regime duration filter
        current_regime = None
        regime_start = 0
        
        for i, row in regimes_df.iterrows():
            if row['regime'] != current_regime:
                # Check if previous regime lasted long enough
                if current_regime is not None and (i - regime_start) < self.min_regime_duration:
                    # Keep previous regime
                    smoothed_df.loc[regimes_df.index[regime_start:i], 'regime'] = current_regime
                else:
                    # Start new regime
                    current_regime = row['regime']
                    regime_start = i
        
        return smoothed_df
    
    def generate_adaptive_signals(self, regimes_df, returns, volatility_window=20):
        """
        Generate adaptive trading signals based on regime and market conditions.
        
        Parameters:
        -----------
        regimes_df : pd.DataFrame
            DataFrame with regime classifications
        returns : pd.Series
            Series of returns
        volatility_window : int
            Window for volatility calculation
            
        Returns:
        --------
        signals_df : pd.DataFrame
            DataFrame with trading signals and position sizes
        """
        signals_df = regimes_df.copy()
        
        # Calculate rolling volatility
        volatility = returns.rolling(window=volatility_window).std()
        
        # Calculate momentum indicators
        momentum_5 = returns.rolling(window=5).mean()
        momentum_20 = returns.rolling(window=20).mean()
        
        signals = []
        position_sizes = []
        
        for i, row in regimes_df.iterrows():
            regime = row['regime']
            confidence = row['confidence']
            hurst = row['hurst']
            
            # Get current market conditions
            current_vol = volatility.loc[i] if i in volatility.index else 0
            current_momentum_5 = momentum_5.loc[i] if i in momentum_5.index else 0
            current_momentum_20 = momentum_20.loc[i] if i in momentum_20.index else 0
            
            # Generate signal based on regime
            if regime == 'trend' and confidence > self.confidence_threshold:
                # Momentum strategy
                if current_momentum_5 > 0:
                    signal = 1  # Long
                else:
                    signal = -1  # Short
                    
                # Position sizing based on Hurst exponent and volatility
                position_size = min(1.0, confidence * (hurst - 0.5) * 2)
                position_size *= max(0.1, 1.0 - current_vol * 10)  # Reduce size in high volatility
                
            elif regime == 'mean_reversion' and confidence > self.confidence_threshold:
                # Contrarian strategy
                if current_momentum_5 > 0:
                    signal = -1  # Short (expecting reversal)
                else:
                    signal = 1  # Long (expecting reversal)
                    
                # Position sizing based on confidence and volatility
                position_size = min(1.0, confidence * (0.5 - hurst) * 2)
                position_size *= max(0.1, 1.0 - current_vol * 10)
                
            else:
                # Random walk or low confidence
                signal = 0
                position_size = 0
            
            signals.append(signal)
            position_sizes.append(position_size)
        
        signals_df['signal'] = signals
        signals_df['position_size'] = position_sizes
        
        return signals_df


class MultiScaleRegimeDetector:
    """
    Multi-scale regime detection using Hurst exponent at different timeframes.
    """
    
    def __init__(self, scales=[10, 20, 50, 100, 200], method='rs'):
        """
        Initialize multi-scale detector.
        
        Parameters:
        -----------
        scales : list
            List of window sizes for different scales
        method : str
            Method for Hurst calculation
        """
        self.scales = scales
        self.method = method
        self.calculator = HurstExponentCalculator()
        
    def calculate_multi_scale_hurst(self, returns):
        """
        Calculate Hurst exponent at multiple scales.
        
        Parameters:
        -----------
        returns : pd.Series
            Time series of returns
            
        Returns:
        --------
        multi_hurst_df : pd.DataFrame
            DataFrame with Hurst values at different scales
        """
        multi_hurst_data = {}
        
        for scale in self.scales:
            if scale >= len(returns):
                continue
                
            hurst_values = []
            for i in range(scale, len(returns) + 1):
                window_returns = returns.iloc[i - scale:i]
                hurst = self.calculator.calculate_hurst(window_returns, method=self.method)
                hurst_values.append(hurst)
            
            multi_hurst_data[f'hurst_{scale}'] = hurst_values
        
        # Create DataFrame
        max_len = max(len(values) for values in multi_hurst_data.values())
        multi_hurst_df = pd.DataFrame(index=returns.index[max_len - 1:])
        
        for scale, values in multi_hurst_data.items():
            # Pad with NaN to match length
            padded_values = [np.nan] * (max_len - len(values)) + values
            multi_hurst_df[scale] = padded_values
        
        return multi_hurst_df
    
    def detect_scale_consistency(self, multi_hurst_df):
        """
        Detect consistency across scales.
        
        Parameters:
        -----------
        multi_hurst_df : pd.DataFrame
            DataFrame with Hurst values at different scales
            
        Returns:
        --------
        consistency_df : pd.DataFrame
            DataFrame with scale consistency measures
        """
        consistency_df = multi_hurst_df.copy()
        
        # Calculate mean and standard deviation across scales
        hurst_columns = [col for col in multi_hurst_df.columns if col.startswith('hurst_')]
        consistency_df['mean_hurst'] = multi_hurst_df[hurst_columns].mean(axis=1)
        consistency_df['std_hurst'] = multi_hurst_df[hurst_columns].std(axis=1)
        consistency_df['consistency'] = 1.0 / (1.0 + consistency_df['std_hurst'])
        
        # Detect regime based on mean Hurst
        regimes = []
        for mean_hurst in consistency_df['mean_hurst']:
            if mean_hurst > 0.6:
                regimes.append('trend')
            elif mean_hurst < 0.4:
                regimes.append('mean_reversion')
            else:
                regimes.append('random')
        
        consistency_df['regime'] = regimes
        
        return consistency_df
    
    def generate_multi_scale_signals(self, consistency_df, returns):
        """
        Generate signals based on multi-scale analysis.
        
        Parameters:
        -----------
        consistency_df : pd.DataFrame
            DataFrame with scale consistency measures
        returns : pd.Series
            Series of returns
            
        Returns:
        --------
        signals_df : pd.DataFrame
            DataFrame with multi-scale signals
        """
        signals_df = consistency_df.copy()
        
        signals = []
        for i, row in consistency_df.iterrows():
            regime = row['regime']
            consistency = row['consistency']
            mean_hurst = row['mean_hurst']
            
            # Only generate signals if consistency is high
            if consistency > 0.7:
                if regime == 'trend':
                    # Momentum signal
                    recent_return = returns.loc[i] if i in returns.index else 0
                    signal = 1 if recent_return > 0 else -1
                elif regime == 'mean_reversion':
                    # Contrarian signal
                    recent_return = returns.loc[i] if i in returns.index else 0
                    signal = -1 if recent_return > 0 else 1
                else:
                    signal = 0
            else:
                signal = 0
            
            signals.append(signal)
        
        signals_df['signal'] = signals
        
        return signals_df


class RegimeTransitionDetector:
    """
    Detect regime transitions and provide early warning signals.
    """
    
    def __init__(self, transition_threshold=0.1, lookback_window=10):
        """
        Initialize transition detector.
        
        Parameters:
        -----------
        transition_threshold : float
            Threshold for detecting regime transitions
        lookback_window : int
            Window for trend analysis
        """
        self.transition_threshold = transition_threshold
        self.lookback_window = lookback_window
        
    def detect_transitions(self, hurst_series):
        """
        Detect regime transitions in Hurst exponent series.
        
        Parameters:
        -----------
        hurst_series : pd.Series
            Series of Hurst exponent values
            
        Returns:
        --------
        transitions_df : pd.DataFrame
            DataFrame with transition information
        """
        transitions_df = pd.DataFrame(index=hurst_series.index)
        transitions_df['hurst'] = hurst_series
        
        # Calculate rolling statistics
        transitions_df['hurst_mean'] = hurst_series.rolling(window=self.lookback_window).mean()
        transitions_df['hurst_std'] = hurst_series.rolling(window=self.lookback_window).std()
        transitions_df['hurst_trend'] = hurst_series.rolling(window=self.lookback_window).apply(
            lambda x: np.polyfit(range(len(x)), x, 1)[0]
        )
        
        # Detect transitions
        transitions = []
        transition_strength = []
        
        for i in range(self.lookback_window, len(hurst_series)):
            current_hurst = hurst_series.iloc[i]
            mean_hurst = transitions_df['hurst_mean'].iloc[i]
            std_hurst = transitions_df['hurst_std'].iloc[i]
            trend = transitions_df['hurst_trend'].iloc[i]
            
            # Calculate transition strength
            strength = abs(current_hurst - mean_hurst) / (std_hurst + 1e-8)
            
            if strength > self.transition_threshold:
                transitions.append(True)
                transition_strength.append(strength)
            else:
                transitions.append(False)
                transition_strength.append(0)
        
        # Pad with False for initial values
        transitions = [False] * self.lookback_window + transitions
        transition_strength = [0] * self.lookback_window + transition_strength
        
        transitions_df['is_transition'] = transitions
        transitions_df['transition_strength'] = transition_strength
        
        return transitions_df
    
    def predict_regime_changes(self, transitions_df, forecast_horizon=5):
        """
        Predict future regime changes.
        
        Parameters:
        -----------
        transitions_df : pd.DataFrame
            DataFrame with transition information
        forecast_horizon : int
            Number of periods to forecast ahead
            
        Returns:
        --------
        predictions_df : pd.DataFrame
            DataFrame with regime change predictions
        """
        predictions_df = transitions_df.copy()
        
        # Simple prediction based on recent trends
        predictions = []
        for i in range(len(transitions_df)):
            if i < self.lookback_window:
                predictions.append(0)
                continue
            
            # Get recent trend
            recent_trend = transitions_df['hurst_trend'].iloc[i]
            recent_std = transitions_df['hurst_std'].iloc[i]
            
            # Predict future Hurst based on trend
            predicted_hurst = transitions_df['hurst'].iloc[i] + recent_trend * forecast_horizon
            
            # Calculate probability of regime change
            if predicted_hurst > 0.6:
                prob_change = min(1.0, (predicted_hurst - 0.6) / 0.4)
            elif predicted_hurst < 0.4:
                prob_change = min(1.0, (0.4 - predicted_hurst) / 0.4)
            else:
                prob_change = 0
            
            predictions.append(prob_change)
        
        predictions_df['regime_change_probability'] = predictions
        
        return predictions_df


if __name__ == "__main__":
    # Example usage
    print("Advanced Regime Detection System")
    print("===============================")
    
    # Create sample data
    np.random.seed(42)
    n = 1000
    
    # Generate synthetic data with regime changes
    trend_data = np.cumsum(np.random.normal(0.001, 0.02, n//3))
    mean_reversion_data = np.zeros(n//3)
    for i in range(1, n//3):
        mean_reversion_data[i] = 0.9 * mean_reversion_data[i-1] + np.random.normal(0, 0.02)
    
    random_data = np.cumsum(np.random.normal(0, 0.02, n//3))
    
    # Combine data
    combined_data = np.concatenate([trend_data, mean_reversion_data, random_data])
    returns = pd.Series(np.diff(combined_data))
    
    # Test advanced regime detection
    detector = AdvancedRegimeDetector(window_size=50, method='rs')
    hurst_df = detector.calculate_rolling_hurst_with_confidence(returns)
    regimes_df = detector.detect_regimes_with_confidence(hurst_df)
    smoothed_regimes = detector.smooth_regimes(regimes_df)
    signals_df = detector.generate_adaptive_signals(smoothed_regimes, returns)
    
    print(f"Advanced regime detection completed")
    print(f"Regime distribution: {smoothed_regimes['regime'].value_counts()}")
    print(f"Average confidence: {smoothed_regimes['confidence'].mean():.3f}")
    
    # Test multi-scale analysis
    multi_detector = MultiScaleRegimeDetector(scales=[20, 50, 100])
    multi_hurst_df = multi_detector.calculate_multi_scale_hurst(returns)
    consistency_df = multi_detector.detect_scale_consistency(multi_hurst_df)
    multi_signals_df = multi_detector.generate_multi_scale_signals(consistency_df, returns)
    
    print(f"\nMulti-scale analysis completed")
    print(f"Average consistency: {consistency_df['consistency'].mean():.3f}")
    
    # Test transition detection
    transition_detector = RegimeTransitionDetector()
    transitions_df = transition_detector.detect_transitions(hurst_df['hurst'])
    predictions_df = transition_detector.predict_regime_changes(transitions_df)
    
    print(f"\nTransition detection completed")
    print(f"Number of transitions detected: {transitions_df['is_transition'].sum()}")
    print(f"Average transition strength: {transitions_df['transition_strength'].mean():.3f}")