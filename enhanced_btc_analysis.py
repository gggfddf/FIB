#!/usr/bin/env python3
"""
Enhanced Bitcoin Topological Persistence Pattern Analysis

This enhanced version includes:
- Multiple time horizons analysis
- Advanced feature engineering
- Ensemble methods
- Risk management
- Detailed performance metrics
- Interactive visualizations

Author: AI Assistant
Date: 2025
"""

import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, roc_auc_score
from sklearn.pipeline import Pipeline
import gudhi
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr, spearmanr
from scipy.signal import find_peaks
import warnings
warnings.filterwarnings('ignore')

class EnhancedTopologicalAnalyzer:
    """
    Enhanced version of the topological analyzer with advanced features.
    """
    
    def __init__(self, symbol='BTC-USD', period='1d', interval='1m'):
        self.symbol = symbol
        self.period = period
        self.interval = interval
        self.data = None
        self.returns = None
        self.embedded_data = None
        self.topological_features = None
        self.scaler = RobustScaler()  # More robust to outliers
        self.models = {}
        self.results = {}
        
    def fetch_data(self):
        """Fetch market data with error handling."""
        print(f"Fetching {self.symbol} data for {self.period} with {self.interval} intervals...")
        
        try:
            ticker = yf.Ticker(self.symbol)
            self.data = ticker.history(period=self.period, interval=self.interval)
            
            if self.data.empty:
                raise ValueError(f"No data retrieved for {self.symbol}")
                
            print(f"Successfully fetched {len(self.data)} data points")
            print(f"Date range: {self.data.index[0]} to {self.data.index[-1]}")
            
            return self.data
            
        except Exception as e:
            print(f"Error fetching data: {e}")
            return None
    
    def preprocess_data(self):
        """Enhanced preprocessing with additional features."""
        if self.data is None:
            raise ValueError("No data available. Call fetch_data() first.")
        
        print("Preprocessing data with enhanced features...")
        
        # Basic returns
        self.returns = self.data['Close'].pct_change().dropna()
        
        # Technical indicators
        self.data['Returns'] = self.returns
        self.data['Log_Returns'] = np.log(self.data['Close'] / self.data['Close'].shift(1))
        
        # Volatility measures
        self.data['Volatility_5'] = self.returns.rolling(window=5).std()
        self.data['Volatility_20'] = self.returns.rolling(window=20).std()
        self.data['Volatility_ratio'] = self.data['Volatility_5'] / self.data['Volatility_20']
        
        # Volume features
        self.data['Volume_MA_5'] = self.data['Volume'].rolling(window=5).mean()
        self.data['Volume_MA_20'] = self.data['Volume'].rolling(window=20).mean()
        self.data['Volume_ratio'] = self.data['Volume'] / self.data['Volume_MA_20']
        
        # Price features
        self.data['High_Low_ratio'] = self.data['High'] / self.data['Low']
        self.data['Close_Open_ratio'] = self.data['Close'] / self.data['Open']
        self.data['Price_position'] = (self.data['Close'] - self.data['Low']) / (self.data['High'] - self.data['Low'])
        
        # Momentum features
        self.data['Momentum_5'] = self.data['Close'] / self.data['Close'].shift(5) - 1
        self.data['Momentum_10'] = self.data['Close'] / self.data['Close'].shift(10) - 1
        
        # Remove NaN values
        self.data = self.data.dropna()
        
        print(f"Preprocessed data shape: {self.data.shape}")
        return self.data
    
    def create_multiple_embeddings(self, window_sizes=[10, 20, 30], delay=1):
        """
        Create multiple time-delay embeddings with different window sizes.
        
        Args:
            window_sizes (list): List of window sizes to use
            delay (int): Time delay between embedded points
            
        Returns:
            dict: Dictionary of embeddings for each window size
        """
        print(f"Creating multiple embeddings with window sizes: {window_sizes}")
        
        if self.data is None:
            raise ValueError("No data available.")
        
        embeddings = {}
        
        for window_size in window_sizes:
            # Use OHLC data for embedding
            ohlc_data = self.data[['Open', 'High', 'Low', 'Close']].values
            
            embedded_points = []
            
            for i in range(0, len(ohlc_data) - window_size + 1, delay):
                window = ohlc_data[i:i + window_size]
                # Flatten the window to create a single point
                point = window.flatten()
                embedded_points.append(point)
            
            embeddings[window_size] = np.array(embedded_points)
            print(f"Created embedding for window_size={window_size} with shape: {embeddings[window_size].shape}")
        
        self.embedded_data = embeddings
        return embeddings
    
    def compute_advanced_persistent_homology(self, embedding, max_dimension=2, 
                                           max_edge_length=None, method='rips'):
        """
        Compute persistent homology with advanced options.
        
        Args:
            embedding (np.ndarray): Embedded data points
            max_dimension (int): Maximum dimension for homology
            max_edge_length (float): Maximum edge length
            method (str): Method for complex construction ('rips', 'alpha')
            
        Returns:
            dict: Persistence diagrams and additional metrics
        """
        # Standardize the embedded data
        embedded_std = self.scaler.fit_transform(embedding)
        
        # Compute pairwise distances
        distances = pdist(embedded_std)
        
        if max_edge_length is None:
            max_edge_length = np.percentile(distances, 90)  # Use 90th percentile
        
        if method == 'rips':
            # Create Vietoris-Rips complex
            rips_complex = gudhi.RipsComplex(points=embedded_std, max_edge_length=max_edge_length)
            simplex_tree = rips_complex.create_simplex_tree(max_dimension=max_dimension)
        elif method == 'alpha':
            # Create Alpha complex (more efficient for lower dimensions)
            alpha_complex = gudhi.AlphaComplex(points=embedded_std)
            simplex_tree = alpha_complex.create_simplex_tree(max_alpha_square=max_edge_length**2)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Compute persistence
        persistence = simplex_tree.persistence()
        
        # Organize persistence diagrams by dimension
        persistence_diagrams = {i: [] for i in range(max_dimension + 1)}
        
        for (dim, (birth, death)) in persistence:
            if death == float('inf'):
                death = max_edge_length * 1.1
            persistence_diagrams[dim].append((birth, death))
        
        # Additional metrics
        metrics = {
            'max_edge_length': max_edge_length,
            'num_simplices': simplex_tree.num_simplices(),
            'num_vertices': simplex_tree.num_vertices(),
            'distance_stats': {
                'mean': np.mean(distances),
                'std': np.std(distances),
                'min': np.min(distances),
                'max': np.max(distances)
            }
        }
        
        return {
            'persistence_diagrams': persistence_diagrams,
            'metrics': metrics,
            'simplex_tree': simplex_tree
        }
    
    def extract_advanced_features(self, persistence_result):
        """
        Extract advanced topological features including persistence landscapes.
        
        Args:
            persistence_result (dict): Result from compute_advanced_persistent_homology
            
        Returns:
            dict: Advanced topological features
        """
        persistence_diagrams = persistence_result['persistence_diagrams']
        metrics = persistence_result['metrics']
        
        features = {}
        
        # Basic features for each dimension
        for dim, diagram in persistence_diagrams.items():
            if not diagram:
                features[f'dim_{dim}_count'] = 0
                features[f'dim_{dim}_total_lifetime'] = 0
                features[f'dim_{dim}_max_lifetime'] = 0
                features[f'dim_{dim}_mean_lifetime'] = 0
                features[f'dim_{dim}_std_lifetime'] = 0
                features[f'dim_{dim}_median_lifetime'] = 0
                continue
            
            lifetimes = [death - birth for birth, death in diagram]
            births = [birth for birth, death in diagram]
            deaths = [death for birth, death in diagram]
            
            # Basic statistics
            features[f'dim_{dim}_count'] = len(diagram)
            features[f'dim_{dim}_total_lifetime'] = sum(lifetimes)
            features[f'dim_{dim}_max_lifetime'] = max(lifetimes)
            features[f'dim_{dim}_mean_lifetime'] = np.mean(lifetimes)
            features[f'dim_{dim}_std_lifetime'] = np.std(lifetimes)
            features[f'dim_{dim}_median_lifetime'] = np.median(lifetimes)
            
            # Advanced features
            features[f'dim_{dim}_lifetime_skewness'] = self._calculate_skewness(lifetimes)
            features[f'dim_{dim}_lifetime_kurtosis'] = self._calculate_kurtosis(lifetimes)
            
            # Persistence landscape features (simplified)
            if len(lifetimes) > 0:
                features[f'dim_{dim}_landscape_1'] = np.sum([min(lt, 1.0) for lt in lifetimes])
                features[f'dim_{dim}_landscape_2'] = np.sum([min(lt, 2.0) for lt in lifetimes])
            
            # Significant features (top quartile)
            threshold = np.percentile(lifetimes, 75) if lifetimes else 0
            significant_features = [lt for lt in lifetimes if lt > threshold]
            
            features[f'dim_{dim}_significant_count'] = len(significant_features)
            features[f'dim_{dim}_significant_ratio'] = len(significant_features) / len(lifetimes) if lifetimes else 0
            features[f'dim_{dim}_significant_total_lifetime'] = sum(significant_features)
        
        # Global features
        features['total_features'] = sum(len(diagram) for diagram in persistence_diagrams.values())
        features['feature_density'] = features['total_features'] / metrics['num_vertices'] if metrics['num_vertices'] > 0 else 0
        
        # Distance-based features
        features['distance_mean'] = metrics['distance_stats']['mean']
        features['distance_std'] = metrics['distance_stats']['std']
        features['distance_cv'] = features['distance_std'] / features['distance_mean'] if features['distance_mean'] > 0 else 0
        
        return features
    
    def _calculate_skewness(self, data):
        """Calculate skewness of data."""
        if len(data) < 3:
            return 0
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0
        return np.mean([(x - mean) ** 3 for x in data]) / (std ** 3)
    
    def _calculate_kurtosis(self, data):
        """Calculate kurtosis of data."""
        if len(data) < 4:
            return 0
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0
        return np.mean([(x - mean) ** 4 for x in data]) / (std ** 4) - 3
    
    def sliding_window_analysis_enhanced(self, window_size=100, step_size=10, 
                                       max_dimension=2, method='rips'):
        """
        Enhanced sliding window analysis with multiple embeddings.
        
        Args:
            window_size (int): Size of each analysis window
            step_size (int): Step size between windows
            max_dimension (int): Maximum dimension for homology
            method (str): Method for complex construction
            
        Returns:
            pd.DataFrame: Time series of enhanced topological features
        """
        print(f"Performing enhanced sliding window analysis...")
        
        if self.embedded_data is None:
            raise ValueError("No embedded data available.")
        
        # Use the first embedding (window_size=20) for sliding window
        embedding = self.embedded_data[20]  # Assuming 20 is in the window_sizes
        
        feature_series = []
        timestamps = []
        
        for i in range(0, len(embedding) - window_size + 1, step_size):
            # Extract window
            window_data = embedding[i:i + window_size]
            
            # Compute persistent homology
            persistence_result = self.compute_advanced_persistent_homology(
                window_data, max_dimension=max_dimension, method=method
            )
            
            # Extract features
            features = self.extract_advanced_features(persistence_result)
            features['window_start'] = i
            features['window_end'] = i + window_size
            
            feature_series.append(features)
            timestamps.append(self.data.index[i + window_size - 1])
        
        # Convert to DataFrame
        feature_df = pd.DataFrame(feature_series, index=timestamps)
        
        print(f"Created enhanced feature time series with {len(feature_df)} windows")
        return feature_df
    
    def create_enhanced_trading_signals(self, feature_df, lookforward_periods=[1, 3, 5, 10]):
        """
        Create trading signals for multiple time horizons.
        
        Args:
            feature_df (pd.DataFrame): Time series of topological features
            lookforward_periods (list): List of lookforward periods
            
        Returns:
            pd.DataFrame: Features with multiple trading signals
        """
        print(f"Creating enhanced trading signals for periods: {lookforward_periods}")
        
        signal_data = feature_df.copy()
        
        # Calculate future returns for multiple horizons
        for period in lookforward_periods:
            future_returns = self.data['Returns'].shift(-period)
            signal_data[f'future_return_{period}'] = future_returns[signal_data.index]
            signal_data[f'future_direction_{period}'] = (signal_data[f'future_return_{period}'] > 0).astype(int)
            
            # Volatility-adjusted returns
            volatility = self.data['Volatility_20'].shift(-period)
            signal_data[f'future_sharpe_{period}'] = signal_data[f'future_return_{period}'] / volatility[signal_data.index]
        
        # Remove NaN values
        signal_data = signal_data.dropna()
        
        print(f"Created {len(signal_data)} enhanced trading signals")
        return signal_data
    
    def train_ensemble_models(self, signal_data, target_column='future_direction_5', test_size=0.2):
        """
        Train ensemble of models for robust predictions.
        
        Args:
            signal_data (pd.DataFrame): Data with features and targets
            target_column (str): Target column name
            test_size (float): Proportion of data for testing
            
        Returns:
            dict: Trained models and their performance
        """
        print(f"Training ensemble models with target: {target_column}")
        
        # Prepare features
        feature_columns = [col for col in signal_data.columns 
                          if not col.startswith(('future_', 'window_'))]
        
        X = signal_data[feature_columns]
        y = signal_data[target_column]
        
        # Time series split
        split_point = int(len(signal_data) * (1 - test_size))
        X_train, X_test = X[:split_point], X[split_point:]
        y_train, y_test = y[:split_point], y[split_point:]
        
        # Define models
        models = {
            'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
            'GradientBoosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000),
            'SVM': SVC(probability=True, random_state=42)
        }
        
        results = {}
        
        for name, model in models.items():
            print(f"Training {name}...")
            
            # Train model
            model.fit(X_train, y_train)
            
            # Predictions
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Metrics
            accuracy = accuracy_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_prob) if y_prob is not None else None
            
            # Feature importance
            if hasattr(model, 'feature_importances_'):
                feature_importance = pd.DataFrame({
                    'feature': feature_columns,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=False)
            else:
                feature_importance = None
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'auc': auc,
                'predictions': y_pred,
                'probabilities': y_prob,
                'feature_importance': feature_importance
            }
            
            print(f"{name} - Accuracy: {accuracy:.4f}, AUC: {auc:.4f if auc else 'N/A'}")
        
        self.models = results
        return results
    
    def ensemble_predict(self, X, method='voting'):
        """
        Make ensemble predictions.
        
        Args:
            X: Feature matrix
            method (str): Ensemble method ('voting', 'averaging')
            
        Returns:
            np.ndarray: Ensemble predictions
        """
        if not self.models:
            raise ValueError("No models trained. Call train_ensemble_models() first.")
        
        if method == 'voting':
            # Majority voting
            predictions = []
            for name, result in self.models.items():
                pred = result['model'].predict(X)
                predictions.append(pred)
            
            # Majority vote
            ensemble_pred = np.round(np.mean(predictions, axis=0)).astype(int)
            
        elif method == 'averaging':
            # Average probabilities
            probabilities = []
            for name, result in self.models.items():
                if result['probabilities'] is not None:
                    prob = result['model'].predict_proba(X)[:, 1]
                    probabilities.append(prob)
            
            if probabilities:
                avg_prob = np.mean(probabilities, axis=0)
                ensemble_pred = (avg_prob > 0.5).astype(int)
            else:
                ensemble_pred = self.models['RandomForest']['model'].predict(X)
        
        return ensemble_pred
    
    def backtest_enhanced_strategy(self, signal_data, target_column='future_direction_5', 
                                 confidence_threshold=0.6, risk_free_rate=0.02):
        """
        Enhanced backtesting with risk management.
        
        Args:
            signal_data (pd.DataFrame): Data with features and targets
            target_column (str): Target column name
            confidence_threshold (float): Confidence threshold for trades
            risk_free_rate (float): Risk-free rate for Sharpe calculation
            
        Returns:
            dict: Comprehensive backtest results
        """
        print(f"Backtesting enhanced strategy...")
        
        # Prepare features
        feature_columns = [col for col in signal_data.columns 
                          if not col.startswith(('future_', 'window_'))]
        
        X = signal_data[feature_columns]
        
        # Get ensemble predictions
        predictions = self.ensemble_predict(X, method='averaging')
        
        # Get average probabilities from all models
        probabilities = []
        for name, result in self.models.items():
            if result['probabilities'] is not None:
                prob = result['model'].predict_proba(X)[:, 1]
                probabilities.append(prob)
        
        avg_probabilities = np.mean(probabilities, axis=0) if probabilities else np.full(len(X), 0.5)
        
        # Create trading signals based on confidence
        trade_signals = (avg_probabilities > confidence_threshold).astype(int)
        
        # Calculate strategy returns
        future_returns = signal_data[target_column.replace('direction', 'return')]
        strategy_returns = future_returns * trade_signals
        
        # Performance metrics
        total_return = (1 + strategy_returns).prod() - 1
        annualized_return = (1 + total_return) ** (252 / len(strategy_returns)) - 1
        volatility = strategy_returns.std() * np.sqrt(252)
        sharpe_ratio = (annualized_return - risk_free_rate) / volatility if volatility > 0 else 0
        
        # Additional metrics
        win_rate = (strategy_returns > 0).mean()
        max_drawdown = (strategy_returns.cumsum() - strategy_returns.cumsum().expanding().max()).min()
        
        # Calmar ratio
        calmar_ratio = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0
        
        # Sortino ratio (downside deviation)
        downside_returns = strategy_returns[strategy_returns < 0]
        downside_deviation = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 0
        sortino_ratio = (annualized_return - risk_free_rate) / downside_deviation if downside_deviation > 0 else 0
        
        results = {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'calmar_ratio': calmar_ratio,
            'win_rate': win_rate,
            'max_drawdown': max_drawdown,
            'num_trades': trade_signals.sum(),
            'trade_frequency': trade_signals.sum() / len(trade_signals),
            'strategy_returns': strategy_returns,
            'predictions': predictions,
            'probabilities': avg_probabilities,
            'trade_signals': trade_signals
        }
        
        print(f"Enhanced Backtest Results:")
        print(f"Total Return: {total_return:.4f}")
        print(f"Annualized Return: {annualized_return:.4f}")
        print(f"Volatility: {volatility:.4f}")
        print(f"Sharpe Ratio: {sharpe_ratio:.4f}")
        print(f"Sortino Ratio: {sortino_ratio:.4f}")
        print(f"Calmar Ratio: {calmar_ratio:.4f}")
        print(f"Win Rate: {win_rate:.4f}")
        print(f"Max Drawdown: {max_drawdown:.4f}")
        print(f"Number of Trades: {trade_signals.sum()}")
        print(f"Trade Frequency: {trade_signals.sum() / len(trade_signals):.4f}")
        
        return results
    
    def create_interactive_visualizations(self, feature_df, backtest_results):
        """
        Create interactive visualizations using Plotly.
        
        Args:
            feature_df (pd.DataFrame): Time series of topological features
            backtest_results (dict): Backtest results
        """
        print("Creating interactive visualizations...")
        
        # Create subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('BTC Price', 'Topological Features', 'Strategy Performance', 
                          'Prediction Confidence', 'Feature Importance', 'Returns Distribution'),
            specs=[[{"secondary_y": True}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # 1. BTC Price
        fig.add_trace(
            go.Scatter(x=self.data.index, y=self.data['Close'], 
                      name='BTC Price', line=dict(color='blue')),
            row=1, col=1
        )
        
        # 2. Topological Features
        if 'dim_1_count' in feature_df.columns:
            fig.add_trace(
                go.Scatter(x=feature_df.index, y=feature_df['dim_1_count'], 
                          name='1D Loops', line=dict(color='red')),
                row=1, col=2
            )
            fig.add_trace(
                go.Scatter(x=feature_df.index, y=feature_df['dim_0_count'], 
                          name='0D Clusters', line=dict(color='green')),
                row=1, col=2
            )
        
        # 3. Strategy Performance
        if 'strategy_returns' in backtest_results:
            cumulative_returns = (1 + backtest_results['strategy_returns']).cumprod()
            fig.add_trace(
                go.Scatter(x=cumulative_returns.index, y=cumulative_returns, 
                          name='Cumulative Returns', line=dict(color='purple')),
                row=2, col=1
            )
        
        # 4. Prediction Confidence
        if 'probabilities' in backtest_results:
            fig.add_trace(
                go.Histogram(x=backtest_results['probabilities'], 
                           name='Confidence Distribution', nbinsx=20),
                row=2, col=2
            )
        
        # 5. Feature Importance (from best model)
        best_model = max(self.models.items(), key=lambda x: x[1]['accuracy'])
        if best_model[1]['feature_importance'] is not None:
            top_features = best_model[1]['feature_importance'].head(10)
            fig.add_trace(
                go.Bar(x=top_features['importance'], y=top_features['feature'], 
                      orientation='h', name='Feature Importance'),
                row=3, col=1
            )
        
        # 6. Returns Distribution
        if 'strategy_returns' in backtest_results:
            fig.add_trace(
                go.Histogram(x=backtest_results['strategy_returns'], 
                           name='Returns Distribution', nbinsx=20),
                row=3, col=2
            )
        
        # Update layout
        fig.update_layout(
            title='Enhanced Bitcoin Topological Analysis Dashboard',
            height=1200,
            showlegend=True
        )
        
        # Save interactive plot
        fig.write_html('/workspace/enhanced_btc_analysis.html')
        print("Interactive visualizations saved to enhanced_btc_analysis.html")
        
        return fig

def main():
    """
    Main execution function for enhanced analysis.
    """
    print("=" * 70)
    print("Enhanced Bitcoin Topological Persistence Pattern Analysis")
    print("=" * 70)
    
    # Initialize enhanced analyzer
    analyzer = EnhancedTopologicalAnalyzer(symbol='BTC-USD', period='1d', interval='1m')
    
    # Step 1: Fetch and preprocess data
    data = analyzer.fetch_data()
    if data is None:
        return
    
    analyzer.preprocess_data()
    
    # Step 2: Create multiple embeddings
    embeddings = analyzer.create_multiple_embeddings(window_sizes=[10, 20, 30], delay=1)
    
    # Step 3: Enhanced sliding window analysis
    feature_df = analyzer.sliding_window_analysis_enhanced(
        window_size=100, step_size=10, max_dimension=2, method='rips'
    )
    
    # Step 4: Create enhanced trading signals
    signal_data = analyzer.create_enhanced_trading_signals(
        feature_df, lookforward_periods=[1, 3, 5, 10]
    )
    
    # Step 5: Train ensemble models
    model_results = analyzer.train_ensemble_models(
        signal_data, target_column='future_direction_5', test_size=0.2
    )
    
    # Step 6: Enhanced backtesting
    backtest_results = analyzer.backtest_enhanced_strategy(
        signal_data, target_column='future_direction_5', 
        confidence_threshold=0.6, risk_free_rate=0.02
    )
    
    # Step 7: Interactive visualizations
    fig = analyzer.create_interactive_visualizations(feature_df, backtest_results)
    
    # Step 8: Generate comprehensive report
    print("\n" + "=" * 70)
    print("COMPREHENSIVE ANALYSIS REPORT")
    print("=" * 70)
    
    print(f"\nData Summary:")
    print(f"  Total data points: {len(analyzer.data)}")
    print(f"  Date range: {analyzer.data.index[0]} to {analyzer.data.index[-1]}")
    print(f"  Feature windows: {len(feature_df)}")
    
    print(f"\nTopological Features Summary:")
    feature_cols = [col for col in feature_df.columns if col.startswith('dim_')]
    for col in feature_cols[:10]:  # Show first 10 features
        print(f"  {col}: {feature_df[col].mean():.4f} ± {feature_df[col].std():.4f}")
    
    print(f"\nModel Performance:")
    for name, result in model_results.items():
        print(f"  {name}: Accuracy={result['accuracy']:.4f}, AUC={result['auc']:.4f if result['auc'] else 'N/A'}")
    
    print(f"\nStrategy Performance:")
    print(f"  Total Return: {backtest_results['total_return']:.4f}")
    print(f"  Annualized Return: {backtest_results['annualized_return']:.4f}")
    print(f"  Sharpe Ratio: {backtest_results['sharpe_ratio']:.4f}")
    print(f"  Sortino Ratio: {backtest_results['sortino_ratio']:.4f}")
    print(f"  Calmar Ratio: {backtest_results['calmar_ratio']:.4f}")
    print(f"  Win Rate: {backtest_results['win_rate']:.4f}")
    print(f"  Max Drawdown: {backtest_results['max_drawdown']:.4f}")
    print(f"  Number of Trades: {backtest_results['num_trades']}")
    
    print("\n" + "=" * 70)
    print("Enhanced Analysis Complete!")
    print("=" * 70)

if __name__ == "__main__":
    main()