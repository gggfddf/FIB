#!/usr/bin/env python3
"""
Bitcoin Topological Persistence Pattern Analysis

This module implements topological data analysis (TDA) for financial time series,
specifically using persistent homology to detect geometric patterns in BTC price data.

Core Concept:
- Map OHLCV data into higher-dimensional metric space using time-delay embedding
- Construct Vietoris-Rips complexes and compute persistent homology
- Extract topological features (0D clusters, 1D loops) as trading signals
- Use these features in machine learning models for trend prediction

Author: AI Assistant
Date: 2025
"""

import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error
import gudhi
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings('ignore')

class TopologicalDataAnalyzer:
    """
    Main class for topological analysis of financial time series data.
    """
    
    def __init__(self, symbol='BTC-USD', period='1d', interval='1m'):
        """
        Initialize the analyzer with market data parameters.
        
        Args:
            symbol (str): Trading symbol (default: 'BTC-USD')
            period (str): Data period (default: '1d' for 1 day max)
            interval (str): Data interval (default: '1m' for 1-minute bars)
        """
        self.symbol = symbol
        self.period = period
        self.interval = interval
        self.data = None
        self.returns = None
        self.embedded_data = None
        self.topological_features = None
        self.scaler = StandardScaler()
        
    def fetch_data(self):
        """
        Fetch market data using yfinance.
        
        Returns:
            pd.DataFrame: OHLCV data
        """
        print(f"Fetching {self.symbol} data for {self.period} with {self.interval} intervals...")
        
        try:
            ticker = yf.Ticker(self.symbol)
            self.data = ticker.history(period=self.period, interval=self.interval)
            
            if self.data.empty:
                raise ValueError(f"No data retrieved for {self.symbol}")
                
            print(f"Successfully fetched {len(self.data)} data points")
            print(f"Date range: {self.data.index[0]} to {self.data.index[-1]}")
            print(f"Columns: {list(self.data.columns)}")
            
            return self.data
            
        except Exception as e:
            print(f"Error fetching data: {e}")
            return None
    
    def preprocess_data(self):
        """
        Preprocess the OHLCV data and calculate returns.
        
        Returns:
            pd.DataFrame: Preprocessed data with returns
        """
        if self.data is None:
            raise ValueError("No data available. Call fetch_data() first.")
        
        print("Preprocessing data...")
        
        # Calculate returns
        self.returns = self.data['Close'].pct_change().dropna()
        
        # Calculate additional features
        self.data['Returns'] = self.returns
        self.data['Log_Returns'] = np.log(self.data['Close'] / self.data['Close'].shift(1))
        self.data['Volatility'] = self.returns.rolling(window=20).std()
        self.data['Volume_MA'] = self.data['Volume'].rolling(window=20).mean()
        
        # Remove NaN values
        self.data = self.data.dropna()
        
        print(f"Preprocessed data shape: {self.data.shape}")
        return self.data
    
    def create_time_delay_embedding(self, window_size=20, delay=1, dimensions=4):
        """
        Create time-delay embedding of the price data for topological analysis.
        
        Args:
            window_size (int): Size of the sliding window
            delay (int): Time delay between embedded points
            dimensions (int): Number of dimensions for embedding (OHLC = 4)
            
        Returns:
            np.ndarray: Embedded data points
        """
        print(f"Creating time-delay embedding with window_size={window_size}, delay={delay}, dimensions={dimensions}")
        
        if self.data is None:
            raise ValueError("No data available. Call fetch_data() and preprocess_data() first.")
        
        # Use OHLC data for embedding
        ohlc_data = self.data[['Open', 'High', 'Low', 'Close']].values
        
        embedded_points = []
        
        for i in range(0, len(ohlc_data) - window_size + 1, delay):
            window = ohlc_data[i:i + window_size]
            # Flatten the window to create a single point in high-dimensional space
            point = window.flatten()
            embedded_points.append(point)
        
        self.embedded_data = np.array(embedded_points)
        print(f"Created embedding with shape: {self.embedded_data.shape}")
        
        return self.embedded_data
    
    def compute_persistent_homology(self, max_dimension=2, max_edge_length=None):
        """
        Compute persistent homology using Vietoris-Rips complex.
        
        Args:
            max_dimension (int): Maximum dimension for homology computation
            max_edge_length (float): Maximum edge length for the complex
            
        Returns:
            dict: Persistence diagrams for each dimension
        """
        print("Computing persistent homology...")
        
        if self.embedded_data is None:
            raise ValueError("No embedded data available. Call create_time_delay_embedding() first.")
        
        # Standardize the embedded data
        embedded_std = self.scaler.fit_transform(self.embedded_data)
        
        # Compute pairwise distances
        distances = pdist(embedded_std)
        
        if max_edge_length is None:
            max_edge_length = np.percentile(distances, 95)  # Use 95th percentile
        
        print(f"Max edge length: {max_edge_length:.4f}")
        
        # Create Vietoris-Rips complex
        rips_complex = gudhi.RipsComplex(points=embedded_std, max_edge_length=max_edge_length)
        simplex_tree = rips_complex.create_simplex_tree(max_dimension=max_dimension)
        
        # Compute persistence
        persistence = simplex_tree.persistence()
        
        # Organize persistence diagrams by dimension
        persistence_diagrams = {i: [] for i in range(max_dimension + 1)}
        
        for (dim, (birth, death)) in persistence:
            if death == float('inf'):
                death = max_edge_length * 1.1  # Cap infinite death times
            persistence_diagrams[dim].append((birth, death))
        
        print(f"Found {len(persistence_diagrams[0])} 0D features (clusters)")
        print(f"Found {len(persistence_diagrams[1])} 1D features (loops)")
        if max_dimension >= 2:
            print(f"Found {len(persistence_diagrams[2])} 2D features (voids)")
        
        return persistence_diagrams
    
    def extract_topological_features(self, persistence_diagrams):
        """
        Extract meaningful features from persistence diagrams.
        
        Args:
            persistence_diagrams (dict): Persistence diagrams by dimension
            
        Returns:
            dict: Extracted topological features
        """
        print("Extracting topological features...")
        
        features = {}
        
        for dim, diagram in persistence_diagrams.items():
            if not diagram:
                features[f'dim_{dim}_count'] = 0
                features[f'dim_{dim}_total_lifetime'] = 0
                features[f'dim_{dim}_max_lifetime'] = 0
                features[f'dim_{dim}_mean_lifetime'] = 0
                features[f'dim_{dim}_std_lifetime'] = 0
                continue
            
            lifetimes = [death - birth for birth, death in diagram]
            
            features[f'dim_{dim}_count'] = len(diagram)
            features[f'dim_{dim}_total_lifetime'] = sum(lifetimes)
            features[f'dim_{dim}_max_lifetime'] = max(lifetimes) if lifetimes else 0
            features[f'dim_{dim}_mean_lifetime'] = np.mean(lifetimes) if lifetimes else 0
            features[f'dim_{dim}_std_lifetime'] = np.std(lifetimes) if lifetimes else 0
            
            # Additional features for significant features (lifetime > threshold)
            threshold = np.percentile(lifetimes, 75) if lifetimes else 0
            significant_features = [lt for lt in lifetimes if lt > threshold]
            
            features[f'dim_{dim}_significant_count'] = len(significant_features)
            features[f'dim_{dim}_significant_total_lifetime'] = sum(significant_features) if significant_features else 0
        
        self.topological_features = features
        return features
    
    def sliding_window_analysis(self, window_size=100, step_size=10, max_dimension=2):
        """
        Perform sliding window topological analysis.
        
        Args:
            window_size (int): Size of each analysis window
            step_size (int): Step size between windows
            max_dimension (int): Maximum dimension for homology
            
        Returns:
            pd.DataFrame: Time series of topological features
        """
        print(f"Performing sliding window analysis with window_size={window_size}, step_size={step_size}")
        
        if self.embedded_data is None:
            raise ValueError("No embedded data available.")
        
        feature_series = []
        timestamps = []
        
        for i in range(0, len(self.embedded_data) - window_size + 1, step_size):
            # Extract window
            window_data = self.embedded_data[i:i + window_size]
            
            # Standardize window data
            window_std = self.scaler.fit_transform(window_data)
            
            # Compute distances
            distances = pdist(window_std)
            max_edge_length = np.percentile(distances, 95)
            
            # Create Rips complex and compute persistence
            rips_complex = gudhi.RipsComplex(points=window_std, max_edge_length=max_edge_length)
            simplex_tree = rips_complex.create_simplex_tree(max_dimension=max_dimension)
            persistence = simplex_tree.persistence()
            
            # Extract features
            persistence_diagrams = {i: [] for i in range(max_dimension + 1)}
            for (dim, (birth, death)) in persistence:
                if death == float('inf'):
                    death = max_edge_length * 1.1
                persistence_diagrams[dim].append((birth, death))
            
            features = self.extract_topological_features(persistence_diagrams)
            features['window_start'] = i
            features['window_end'] = i + window_size
            
            feature_series.append(features)
            timestamps.append(self.data.index[i + window_size - 1])
        
        # Convert to DataFrame
        feature_df = pd.DataFrame(feature_series, index=timestamps)
        
        print(f"Created feature time series with {len(feature_df)} windows")
        return feature_df
    
    def create_trading_signals(self, feature_df, lookforward=5):
        """
        Create trading signals based on topological features.
        
        Args:
            feature_df (pd.DataFrame): Time series of topological features
            lookforward (int): Number of periods to look forward for target
            
        Returns:
            pd.DataFrame: Features with trading signals
        """
        print(f"Creating trading signals with {lookforward}-period lookforward...")
        
        # Calculate future returns
        future_returns = self.data['Returns'].shift(-lookforward)
        
        # Align features with future returns
        aligned_data = feature_df.copy()
        aligned_data['future_return'] = future_returns[aligned_data.index]
        aligned_data['future_direction'] = (aligned_data['future_return'] > 0).astype(int)
        
        # Remove NaN values
        aligned_data = aligned_data.dropna()
        
        print(f"Created {len(aligned_data)} trading signals")
        return aligned_data
    
    def train_ml_model(self, signal_data, target_column='future_direction', test_size=0.2):
        """
        Train machine learning model using topological features.
        
        Args:
            signal_data (pd.DataFrame): Data with features and targets
            target_column (str): Target column name
            test_size (float): Proportion of data for testing
            
        Returns:
            tuple: (model, test_accuracy, feature_importance)
        """
        print(f"Training ML model with target: {target_column}")
        
        # Prepare features (exclude non-feature columns)
        feature_columns = [col for col in signal_data.columns 
                          if col not in ['future_return', 'future_direction', 'window_start', 'window_end']]
        
        X = signal_data[feature_columns]
        y = signal_data[target_column]
        
        # Time series split for proper validation
        split_point = int(len(signal_data) * (1 - test_size))
        X_train, X_test = X[:split_point], X[split_point:]
        y_train, y_test = y[:split_point], y[split_point:]
        
        # Train Random Forest
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': feature_columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"Model accuracy: {accuracy:.4f}")
        print("Top 10 most important features:")
        print(feature_importance.head(10))
        
        return model, accuracy, feature_importance
    
    def backtest_strategy(self, signal_data, model, threshold=0.6):
        """
        Backtest the trading strategy.
        
        Args:
            signal_data (pd.DataFrame): Data with features and targets
            model: Trained ML model
            threshold (float): Confidence threshold for trades
            
        Returns:
            dict: Backtest results
        """
        print(f"Backtesting strategy with confidence threshold: {threshold}")
        
        # Prepare features
        feature_columns = [col for col in signal_data.columns 
                          if col not in ['future_return', 'future_direction', 'window_start', 'window_end']]
        
        X = signal_data[feature_columns]
        
        # Get predictions and probabilities
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)[:, 1]  # Probability of positive class
        
        # Create trading signals based on confidence
        trade_signals = (probabilities > threshold).astype(int)
        
        # Calculate strategy returns
        strategy_returns = signal_data['future_return'] * trade_signals
        
        # Performance metrics
        total_return = (1 + strategy_returns).prod() - 1
        sharpe_ratio = strategy_returns.mean() / strategy_returns.std() * np.sqrt(252) if strategy_returns.std() > 0 else 0
        win_rate = (strategy_returns > 0).mean()
        max_drawdown = (strategy_returns.cumsum() - strategy_returns.cumsum().expanding().max()).min()
        
        results = {
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'win_rate': win_rate,
            'max_drawdown': max_drawdown,
            'num_trades': trade_signals.sum(),
            'strategy_returns': strategy_returns,
            'predictions': predictions,
            'probabilities': probabilities
        }
        
        print(f"Backtest Results:")
        print(f"Total Return: {total_return:.4f}")
        print(f"Sharpe Ratio: {sharpe_ratio:.4f}")
        print(f"Win Rate: {win_rate:.4f}")
        print(f"Max Drawdown: {max_drawdown:.4f}")
        print(f"Number of Trades: {trade_signals.sum()}")
        
        return results
    
    def visualize_results(self, feature_df, backtest_results, persistence_diagrams=None):
        """
        Create comprehensive visualizations of the analysis.
        
        Args:
            feature_df (pd.DataFrame): Time series of topological features
            backtest_results (dict): Backtest results
            persistence_diagrams (dict): Persistence diagrams
        """
        print("Creating visualizations...")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Bitcoin Topological Persistence Analysis', fontsize=16)
        
        # 1. Price and Returns
        axes[0, 0].plot(self.data.index, self.data['Close'], label='BTC Price', alpha=0.7)
        axes[0, 0].set_title('BTC Price')
        axes[0, 0].set_ylabel('Price (USD)')
        axes[0, 0].legend()
        
        # 2. Topological Features Over Time
        if 'dim_1_count' in feature_df.columns:
            axes[0, 1].plot(feature_df.index, feature_df['dim_1_count'], label='1D Loops', alpha=0.7)
            axes[0, 1].plot(feature_df.index, feature_df['dim_0_count'], label='0D Clusters', alpha=0.7)
            axes[0, 1].set_title('Topological Features Over Time')
            axes[0, 1].set_ylabel('Feature Count')
            axes[0, 1].legend()
        
        # 3. Feature Importance
        if 'feature_importance' in backtest_results:
            top_features = backtest_results['feature_importance'].head(10)
            axes[0, 2].barh(range(len(top_features)), top_features['importance'])
            axes[0, 2].set_yticks(range(len(top_features)))
            axes[0, 2].set_yticklabels(top_features['feature'])
            axes[0, 2].set_title('Top 10 Feature Importance')
            axes[0, 2].set_xlabel('Importance')
        
        # 4. Strategy Returns
        if 'strategy_returns' in backtest_results:
            cumulative_returns = (1 + backtest_results['strategy_returns']).cumprod()
            axes[1, 0].plot(cumulative_returns.index, cumulative_returns, label='Strategy')
            axes[1, 0].set_title('Cumulative Strategy Returns')
            axes[1, 0].set_ylabel('Cumulative Return')
            axes[1, 0].legend()
        
        # 5. Prediction Confidence
        if 'probabilities' in backtest_results:
            axes[1, 1].hist(backtest_results['probabilities'], bins=20, alpha=0.7)
            axes[1, 1].axvline(0.6, color='red', linestyle='--', label='Threshold')
            axes[1, 1].set_title('Prediction Confidence Distribution')
            axes[1, 1].set_xlabel('Confidence')
            axes[1, 1].set_ylabel('Frequency')
            axes[1, 1].legend()
        
        # 6. Persistence Diagram (if available)
        if persistence_diagrams and persistence_diagrams[1]:
            dim1_diagram = persistence_diagrams[1]
            births = [point[0] for point in dim1_diagram]
            deaths = [point[1] for point in dim1_diagram]
            axes[1, 2].scatter(births, deaths, alpha=0.6)
            axes[1, 2].plot([0, max(max(births), max(deaths))], [0, max(max(births), max(deaths))], 'r--', alpha=0.5)
            axes[1, 2].set_title('1D Persistence Diagram')
            axes[1, 2].set_xlabel('Birth')
            axes[1, 2].set_ylabel('Death')
        
        plt.tight_layout()
        plt.savefig('/workspace/btc_topological_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Visualizations saved to btc_topological_analysis.png")

def main():
    """
    Main execution function.
    """
    print("=" * 60)
    print("Bitcoin Topological Persistence Pattern Analysis")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = TopologicalDataAnalyzer(symbol='BTC-USD', period='1d', interval='1m')
    
    # Step 1: Fetch and preprocess data
    data = analyzer.fetch_data()
    if data is None:
        return
    
    analyzer.preprocess_data()
    
    # Step 2: Create time-delay embedding
    analyzer.create_time_delay_embedding(window_size=20, delay=1, dimensions=4)
    
    # Step 3: Compute persistent homology
    persistence_diagrams = analyzer.compute_persistent_homology(max_dimension=2)
    
    # Step 4: Extract topological features
    features = analyzer.extract_topological_features(persistence_diagrams)
    print("\nTopological Features:")
    for key, value in features.items():
        print(f"  {key}: {value:.4f}")
    
    # Step 5: Sliding window analysis
    feature_df = analyzer.sliding_window_analysis(window_size=100, step_size=10)
    
    # Step 6: Create trading signals
    signal_data = analyzer.create_trading_signals(feature_df, lookforward=5)
    
    # Step 7: Train ML model
    model, accuracy, feature_importance = analyzer.train_ml_model(signal_data)
    
    # Step 8: Backtest strategy
    backtest_results = analyzer.backtest_strategy(signal_data, model, threshold=0.6)
    backtest_results['feature_importance'] = feature_importance
    
    # Step 9: Visualize results
    analyzer.visualize_results(feature_df, backtest_results, persistence_diagrams)
    
    print("\n" + "=" * 60)
    print("Analysis Complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()