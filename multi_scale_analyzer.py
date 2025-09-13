"""
Multi-Scale Hurst Exponent Analysis
==================================

Advanced multi-scale analysis tools for Hurst exponent including
wavelet analysis, fractal dimension estimation, and multi-timeframe
regime detection.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats, signal
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

from hurst_exponent_system import HurstExponentCalculator

class WaveletHurstAnalyzer:
    """
    Hurst exponent analysis using wavelet transforms.
    """
    
    def __init__(self, wavelet='db4', max_level=8):
        """
        Initialize wavelet analyzer.
        
        Parameters:
        -----------
        wavelet : str
            Wavelet type ('db4', 'haar', 'coif2', etc.)
        max_level : int
            Maximum decomposition level
        """
        self.wavelet = wavelet
        self.max_level = max_level
        
    def calculate_wavelet_hurst(self, returns):
        """
        Calculate Hurst exponent using wavelet analysis.
        
        Parameters:
        -----------
        returns : array-like
            Time series of returns
            
        Returns:
        --------
        hurst : float
            Wavelet-based Hurst exponent
        """
        try:
            import pywt
        except ImportError:
            print("PyWavelets not installed. Using alternative method.")
            return self._alternative_wavelet_hurst(returns)
        
        # Perform wavelet decomposition
        coeffs = pywt.wavedec(returns, self.wavelet, level=self.max_level)
        
        # Calculate energy at each level
        energies = []
        scales = []
        
        for i, coeff in enumerate(coeffs[1:]):  # Skip approximation coefficients
            energy = np.mean(coeff ** 2)
            if energy > 0:
                energies.append(energy)
                scales.append(2 ** (i + 1))
        
        if len(energies) < 3:
            return 0.5
        
        # Fit power law: log(E) = (2H - 1) * log(scale) + C
        log_scales = np.log(scales)
        log_energies = np.log(energies)
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(log_scales, log_energies)
        
        # Convert slope to Hurst exponent
        hurst = (slope + 1) / 2
        
        return hurst
    
    def _alternative_wavelet_hurst(self, returns):
        """Alternative wavelet-like analysis using moving averages."""
        scales = [2, 4, 8, 16, 32, 64]
        energies = []
        
        for scale in scales:
            if scale >= len(returns):
                continue
                
            # Calculate moving average
            ma = pd.Series(returns).rolling(window=scale).mean()
            
            # Calculate energy (variance of residuals)
            residuals = returns - ma
            energy = np.var(residuals)
            
            if energy > 0:
                energies.append(energy)
            else:
                scales = scales[:-1]
        
        if len(energies) < 3:
            return 0.5
        
        # Fit power law
        log_scales = np.log(scales[:len(energies)])
        log_energies = np.log(energies)
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(log_scales, log_energies)
        hurst = (slope + 1) / 2
        
        return hurst


class FractalDimensionEstimator:
    """
    Estimate fractal dimension using various methods.
    """
    
    def __init__(self):
        self.methods = ['box_counting', 'correlation', 'variation']
    
    def box_counting_dimension(self, returns, box_sizes=None):
        """
        Calculate fractal dimension using box-counting method.
        
        Parameters:
        -----------
        returns : array-like
            Time series of returns
        box_sizes : array-like, optional
            Box sizes for counting
            
        Returns:
        --------
        dimension : float
            Fractal dimension
        """
        if box_sizes is None:
            box_sizes = np.logspace(0.5, 2, 10, dtype=int)
        
        counts = []
        
        for box_size in box_sizes:
            if box_size >= len(returns):
                continue
                
            # Create boxes
            n_boxes = len(returns) // box_size
            if n_boxes == 0:
                continue
            
            # Count non-empty boxes
            count = 0
            for i in range(n_boxes):
                start = i * box_size
                end = start + box_size
                box_data = returns[start:end]
                
                if len(box_data) > 0:
                    box_range = np.max(box_data) - np.min(box_data)
                    if box_range > 0:
                        count += 1
            
            if count > 0:
                counts.append(count)
            else:
                box_sizes = box_sizes[:-1]
        
        if len(counts) < 3:
            return 1.0
        
        # Fit power law: log(N) = -D * log(epsilon) + C
        log_box_sizes = np.log(box_sizes[:len(counts)])
        log_counts = np.log(counts)
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(log_box_sizes, log_counts)
        
        # Fractal dimension is negative of slope
        dimension = -slope
        
        return dimension
    
    def correlation_dimension(self, returns, embedding_dim=2, max_radius=None):
        """
        Calculate correlation dimension.
        
        Parameters:
        -----------
        returns : array-like
            Time series of returns
        embedding_dim : int
            Embedding dimension
        max_radius : float, optional
            Maximum radius for correlation calculation
            
        Returns:
        --------
        dimension : float
            Correlation dimension
        """
        # Create embedded vectors
        embedded = []
        for i in range(len(returns) - embedding_dim + 1):
            embedded.append(returns[i:i + embedding_dim])
        
        embedded = np.array(embedded)
        
        if max_radius is None:
            max_radius = np.std(returns) * 0.1
        
        # Calculate correlation integral
        radii = np.logspace(np.log10(max_radius * 0.01), np.log10(max_radius), 20)
        correlations = []
        
        for radius in radii:
            count = 0
            total_pairs = 0
            
            for i in range(len(embedded)):
                for j in range(i + 1, len(embedded)):
                    distance = np.linalg.norm(embedded[i] - embedded[j])
                    if distance < radius:
                        count += 1
                    total_pairs += 1
            
            if total_pairs > 0:
                correlation = count / total_pairs
                correlations.append(correlation)
            else:
                radii = radii[:-1]
        
        if len(correlations) < 3:
            return 1.0
        
        # Fit power law: log(C) = D * log(r) + C
        log_radii = np.log(radii[:len(correlations)])
        log_correlations = np.log(correlations)
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(log_radii, log_correlations)
        
        return slope


class MultiTimeframeAnalyzer:
    """
    Analyze Hurst exponent across multiple timeframes.
    """
    
    def __init__(self, timeframes=['1min', '5min', '15min', '1hour', '1day']):
        """
        Initialize multi-timeframe analyzer.
        
        Parameters:
        -----------
        timeframes : list
            List of timeframes to analyze
        """
        self.timeframes = timeframes
        self.calculator = HurstExponentCalculator()
        
    def analyze_multi_timeframe_hurst(self, data_dict):
        """
        Analyze Hurst exponent across multiple timeframes.
        
        Parameters:
        -----------
        data_dict : dict
            Dictionary with timeframe as key and DataFrame as value
            
        Returns:
        --------
        analysis_results : dict
            Results of multi-timeframe analysis
        """
        results = {}
        
        for timeframe, data in data_dict.items():
            if data.empty:
                continue
                
            returns = data['log_returns'] if 'log_returns' in data.columns else data['returns']
            
            # Calculate Hurst exponent using different methods
            hurst_rs = self.calculator.calculate_hurst(returns, method='rs')
            hurst_dfa = self.calculator.calculate_hurst(returns, method='dfa')
            
            # Calculate rolling Hurst
            rolling_hurst = self._calculate_rolling_hurst(returns, window=50)
            
            results[timeframe] = {
                'hurst_rs': hurst_rs,
                'hurst_dfa': hurst_dfa,
                'rolling_hurst': rolling_hurst,
                'mean_hurst': rolling_hurst.mean(),
                'std_hurst': rolling_hurst.std(),
                'data_length': len(returns)
            }
        
        return results
    
    def _calculate_rolling_hurst(self, returns, window=50):
        """Calculate rolling Hurst exponent."""
        rolling_hurst = []
        
        for i in range(window, len(returns) + 1):
            window_returns = returns.iloc[i - window:i]
            hurst = self.calculator.calculate_hurst(window_returns, method='rs')
            rolling_hurst.append(hurst)
        
        return pd.Series(rolling_hurst, index=returns.index[window - 1:])
    
    def detect_timeframe_consistency(self, analysis_results):
        """
        Detect consistency across timeframes.
        
        Parameters:
        -----------
        analysis_results : dict
            Results from multi-timeframe analysis
            
        Returns:
        --------
        consistency_metrics : dict
            Consistency metrics across timeframes
        """
        hurst_values = []
        timeframes = []
        
        for tf, results in analysis_results.items():
            hurst_values.append(results['mean_hurst'])
            timeframes.append(tf)
        
        if len(hurst_values) < 2:
            return {}
        
        # Calculate consistency metrics
        hurst_array = np.array(hurst_values)
        
        consistency_metrics = {
            'mean_hurst': np.mean(hurst_array),
            'std_hurst': np.std(hurst_array),
            'min_hurst': np.min(hurst_array),
            'max_hurst': np.max(hurst_array),
            'consistency_score': 1.0 / (1.0 + np.std(hurst_array)),
            'trend_consistency': np.sum(hurst_array > 0.6) / len(hurst_array),
            'mean_reversion_consistency': np.sum(hurst_array < 0.4) / len(hurst_array)
        }
        
        return consistency_metrics


class HiddenMarkovRegimeDetector:
    """
    Hidden Markov Model for regime detection with different Hurst parameters.
    """
    
    def __init__(self, n_states=2, n_iter=100):
        """
        Initialize HMM regime detector.
        
        Parameters:
        -----------
        n_states : int
            Number of hidden states
        n_iter : int
            Number of EM iterations
        """
        self.n_states = n_states
        self.n_iter = n_iter
        self.states = None
        self.transition_matrix = None
        self.emission_params = None
        
    def fit(self, hurst_series):
        """
        Fit HMM to Hurst exponent series.
        
        Parameters:
        -----------
        hurst_series : pd.Series
            Series of Hurst exponent values
            
        Returns:
        --------
        self : HiddenMarkovRegimeDetector
            Fitted model
        """
        hurst_values = hurst_series.values
        
        # Initialize parameters
        self._initialize_parameters(hurst_values)
        
        # EM algorithm
        for iteration in range(self.n_iter):
            # E-step: Calculate state probabilities
            state_probs = self._forward_backward(hurst_values)
            
            # M-step: Update parameters
            self._update_parameters(hurst_values, state_probs)
            
            # Check convergence
            if iteration > 0 and self._check_convergence():
                break
        
        # Get most likely states
        self.states = np.argmax(state_probs, axis=1)
        
        return self
    
    def _initialize_parameters(self, hurst_values):
        """Initialize HMM parameters."""
        # Initialize transition matrix
        self.transition_matrix = np.random.random((self.n_states, self.n_states))
        self.transition_matrix = self.transition_matrix / self.transition_matrix.sum(axis=1, keepdims=True)
        
        # Initialize emission parameters (Gaussian)
        self.emission_params = []
        for state in range(self.n_states):
            # Random initialization
            mean = np.random.uniform(0.3, 0.7)
            std = np.random.uniform(0.05, 0.2)
            self.emission_params.append({'mean': mean, 'std': std})
    
    def _forward_backward(self, hurst_values):
        """Forward-backward algorithm for HMM."""
        n_obs = len(hurst_values)
        
        # Forward pass
        alpha = np.zeros((n_obs, self.n_states))
        
        # Initial probabilities
        for state in range(self.n_states):
            alpha[0, state] = self._emission_probability(hurst_values[0], state)
        
        # Forward recursion
        for t in range(1, n_obs):
            for j in range(self.n_states):
                alpha[t, j] = self._emission_probability(hurst_values[t], j) * \
                             np.sum(alpha[t-1, :] * self.transition_matrix[:, j])
        
        # Backward pass
        beta = np.zeros((n_obs, self.n_states))
        beta[-1, :] = 1.0
        
        # Backward recursion
        for t in range(n_obs - 2, -1, -1):
            for i in range(self.n_states):
                beta[t, i] = np.sum(beta[t+1, :] * self.transition_matrix[i, :] * \
                                  [self._emission_probability(hurst_values[t+1], j) for j in range(self.n_states)])
        
        # State probabilities
        state_probs = alpha * beta
        state_probs = state_probs / state_probs.sum(axis=1, keepdims=True)
        
        return state_probs
    
    def _emission_probability(self, hurst_value, state):
        """Calculate emission probability for given state."""
        params = self.emission_params[state]
        mean = params['mean']
        std = params['std']
        
        # Gaussian probability
        prob = np.exp(-0.5 * ((hurst_value - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))
        
        return prob
    
    def _update_parameters(self, hurst_values, state_probs):
        """Update HMM parameters using EM algorithm."""
        n_obs = len(hurst_values)
        
        # Update emission parameters
        for state in range(self.n_states):
            weights = state_probs[:, state]
            
            # Weighted mean and variance
            mean = np.sum(weights * hurst_values) / np.sum(weights)
            variance = np.sum(weights * (hurst_values - mean) ** 2) / np.sum(weights)
            std = np.sqrt(variance + 1e-8)  # Add small value to avoid division by zero
            
            self.emission_params[state] = {'mean': mean, 'std': std}
        
        # Update transition matrix
        for i in range(self.n_states):
            for j in range(self.n_states):
                numerator = 0
                denominator = 0
                
                for t in range(n_obs - 1):
                    numerator += state_probs[t, i] * self.transition_matrix[i, j] * \
                               self._emission_probability(hurst_values[t+1], j) * state_probs[t+1, j]
                    denominator += state_probs[t, i]
                
                if denominator > 0:
                    self.transition_matrix[i, j] = numerator / denominator
        
        # Normalize transition matrix
        self.transition_matrix = self.transition_matrix / self.transition_matrix.sum(axis=1, keepdims=True)
    
    def _check_convergence(self, tolerance=1e-6):
        """Check for convergence of EM algorithm."""
        # Simple convergence check - can be improved
        return False  # For now, run for fixed number of iterations
    
    def predict_regimes(self, hurst_series):
        """
        Predict regimes for new Hurst exponent series.
        
        Parameters:
        -----------
        hurst_series : pd.Series
            New Hurst exponent series
            
        Returns:
        --------
        regimes : pd.Series
            Predicted regime classifications
        """
        if self.states is None:
            raise ValueError("Model must be fitted before prediction")
        
        # Use Viterbi algorithm for prediction
        regimes = self._viterbi(hurst_series.values)
        
        return pd.Series(regimes, index=hurst_series.index)
    
    def _viterbi(self, hurst_values):
        """Viterbi algorithm for finding most likely state sequence."""
        n_obs = len(hurst_values)
        
        # Initialize
        delta = np.zeros((n_obs, self.n_states))
        psi = np.zeros((n_obs, self.n_states), dtype=int)
        
        # Initial probabilities
        for state in range(self.n_states):
            delta[0, state] = self._emission_probability(hurst_values[0], state)
        
        # Viterbi recursion
        for t in range(1, n_obs):
            for j in range(self.n_states):
                max_prob = 0
                max_state = 0
                
                for i in range(self.n_states):
                    prob = delta[t-1, i] * self.transition_matrix[i, j]
                    if prob > max_prob:
                        max_prob = prob
                        max_state = i
                
                delta[t, j] = max_prob * self._emission_probability(hurst_values[t], j)
                psi[t, j] = max_state
        
        # Backtracking
        states = np.zeros(n_obs, dtype=int)
        states[-1] = np.argmax(delta[-1, :])
        
        for t in range(n_obs - 2, -1, -1):
            states[t] = psi[t + 1, states[t + 1]]
        
        return states


class MultiScaleVisualizer:
    """
    Visualization tools for multi-scale analysis.
    """
    
    def __init__(self):
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    def plot_multi_timeframe_hurst(self, analysis_results, title="Multi-Timeframe Hurst Analysis"):
        """
        Plot Hurst exponent across multiple timeframes.
        
        Parameters:
        -----------
        analysis_results : dict
            Results from multi-timeframe analysis
        title : str
            Plot title
        """
        timeframes = list(analysis_results.keys())
        hurst_rs = [analysis_results[tf]['hurst_rs'] for tf in timeframes]
        hurst_dfa = [analysis_results[tf]['hurst_dfa'] for tf in timeframes]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # R/S Analysis
        bars1 = ax1.bar(timeframes, hurst_rs, color=self.colors[0], alpha=0.7)
        ax1.axhline(y=0.5, color='black', linestyle='--', alpha=0.5, label='Random Walk (H=0.5)')
        ax1.axhline(y=0.6, color='green', linestyle='--', alpha=0.5, label='Trend Threshold (H=0.6)')
        ax1.axhline(y=0.4, color='red', linestyle='--', alpha=0.5, label='Mean Reversion Threshold (H=0.4)')
        ax1.set_ylabel('Hurst Exponent (R/S)')
        ax1.set_title('R/S Analysis Across Timeframes')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars1, hurst_rs):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{value:.3f}', ha='center', va='bottom')
        
        # DFA Analysis
        bars2 = ax2.bar(timeframes, hurst_dfa, color=self.colors[1], alpha=0.7)
        ax2.axhline(y=0.5, color='black', linestyle='--', alpha=0.5, label='Random Walk (H=0.5)')
        ax2.axhline(y=0.6, color='green', linestyle='--', alpha=0.5, label='Trend Threshold (H=0.6)')
        ax2.axhline(y=0.4, color='red', linestyle='--', alpha=0.5, label='Mean Reversion Threshold (H=0.4)')
        ax2.set_ylabel('Hurst Exponent (DFA)')
        ax2.set_title('DFA Analysis Across Timeframes')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars2, hurst_dfa):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{value:.3f}', ha='center', va='bottom')
        
        plt.suptitle(title)
        plt.tight_layout()
        plt.show()
    
    def plot_rolling_hurst_comparison(self, analysis_results, title="Rolling Hurst Comparison"):
        """
        Plot rolling Hurst exponent across timeframes.
        
        Parameters:
        -----------
        analysis_results : dict
            Results from multi-timeframe analysis
        title : str
            Plot title
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        
        for i, (timeframe, results) in enumerate(analysis_results.items()):
            rolling_hurst = results['rolling_hurst']
            ax.plot(rolling_hurst.index, rolling_hurst.values, 
                   label=f'{timeframe} (Mean: {results["mean_hurst"]:.3f})', 
                   color=self.colors[i % len(self.colors)], linewidth=2)
        
        ax.axhline(y=0.5, color='black', linestyle='--', alpha=0.5, label='Random Walk (H=0.5)')
        ax.axhline(y=0.6, color='green', linestyle='--', alpha=0.5, label='Trend Threshold (H=0.6)')
        ax.axhline(y=0.4, color='red', linestyle='--', alpha=0.5, label='Mean Reversion Threshold (H=0.4)')
        
        ax.set_ylabel('Hurst Exponent')
        ax.set_xlabel('Date')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_hmm_regimes(self, hurst_series, hmm_states, title="HMM Regime Detection"):
        """
        Plot HMM regime detection results.
        
        Parameters:
        -----------
        hurst_series : pd.Series
            Hurst exponent series
        hmm_states : array-like
            HMM state sequence
        title : str
            Plot title
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        
        # Plot Hurst exponent
        ax1.plot(hurst_series.index, hurst_series.values, color=self.colors[0], linewidth=1)
        ax1.axhline(y=0.5, color='black', linestyle='--', alpha=0.5, label='Random Walk (H=0.5)')
        ax1.set_ylabel('Hurst Exponent')
        ax1.set_title(title)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot HMM states
        state_colors = [self.colors[i % len(self.colors)] for i in range(len(np.unique(hmm_states)))]
        for state in np.unique(hmm_states):
            mask = hmm_states == state
            ax2.scatter(hurst_series.index[mask], hmm_states[mask], 
                       c=state_colors[state], alpha=0.6, s=20, label=f'State {state}')
        
        ax2.set_ylabel('HMM State')
        ax2.set_xlabel('Date')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    # Example usage
    print("Multi-Scale Hurst Exponent Analysis")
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
    returns = pd.Series(np.diff(combined_data))
    
    # Test wavelet analysis
    wavelet_analyzer = WaveletHurstAnalyzer()
    hurst_wavelet = wavelet_analyzer.calculate_wavelet_hurst(returns)
    print(f"Wavelet Hurst Exponent: {hurst_wavelet:.4f}")
    
    # Test fractal dimension
    fractal_estimator = FractalDimensionEstimator()
    box_dim = fractal_estimator.box_counting_dimension(returns)
    corr_dim = fractal_estimator.correlation_dimension(returns)
    print(f"Box-counting Dimension: {box_dim:.4f}")
    print(f"Correlation Dimension: {corr_dim:.4f}")
    
    # Test HMM regime detection
    hmm_detector = HiddenMarkovRegimeDetector(n_states=2)
    
    # Calculate rolling Hurst
    calculator = HurstExponentCalculator()
    rolling_hurst = []
    window = 50
    
    for i in range(window, len(returns) + 1):
        window_returns = returns.iloc[i - window:i]
        hurst = calculator.calculate_hurst(window_returns, method='rs')
        rolling_hurst.append(hurst)
    
    hurst_series = pd.Series(rolling_hurst, index=returns.index[window - 1:])
    
    # Fit HMM
    hmm_detector.fit(hurst_series)
    hmm_states = hmm_detector.states
    
    print(f"HMM fitted with {hmm_detector.n_states} states")
    print(f"State distribution: {np.bincount(hmm_states)}")
    
    # Test multi-timeframe analysis
    multi_analyzer = MultiTimeframeAnalyzer()
    
    # Create sample multi-timeframe data
    sample_data = {
        '1min': pd.DataFrame({'log_returns': returns.iloc[::1]}),
        '5min': pd.DataFrame({'log_returns': returns.iloc[::5]}),
        '15min': pd.DataFrame({'log_returns': returns.iloc[::15]}),
        '1hour': pd.DataFrame({'log_returns': returns.iloc[::60]}),
        '1day': pd.DataFrame({'log_returns': returns.iloc[::240]})
    }
    
    analysis_results = multi_analyzer.analyze_multi_timeframe_hurst(sample_data)
    consistency_metrics = multi_analyzer.detect_timeframe_consistency(analysis_results)
    
    print(f"\nMulti-timeframe analysis completed")
    print(f"Consistency score: {consistency_metrics.get('consistency_score', 0):.3f}")
    print(f"Mean Hurst across timeframes: {consistency_metrics.get('mean_hurst', 0):.3f}")
    
    # Test visualization
    visualizer = MultiScaleVisualizer()
    visualizer.plot_multi_timeframe_hurst(analysis_results)
    visualizer.plot_rolling_hurst_comparison(analysis_results)
    visualizer.plot_hmm_regimes(hurst_series, hmm_states)