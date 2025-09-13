#!/usr/bin/env python3
"""
Interactive Demo Script for Bitcoin Topological Analysis

This script demonstrates the key features of the topological persistence
analysis system with interactive examples and parameter exploration.

Author: AI Assistant
Date: 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from robust_btc_analysis import RobustTopologicalAnalyzer
import warnings
warnings.filterwarnings('ignore')

def demo_basic_analysis():
    """Demonstrate basic topological analysis."""
    print("=" * 60)
    print("DEMO 1: Basic Topological Analysis")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = RobustTopologicalAnalyzer(symbol='BTC-USD', period='1d', interval='1m')
    
    # Fetch and preprocess data
    print("Fetching BTC data...")
    data = analyzer.fetch_data()
    analyzer.preprocess_data()
    
    # Create embedding
    print("Creating time-delay embedding...")
    analyzer.create_time_delay_embedding(window_size=20, delay=1)
    
    # Compute persistent homology
    print("Computing persistent homology...")
    persistence_diagrams = analyzer.compute_persistent_homology(max_dimension=2)
    
    # Extract features
    features = analyzer.extract_topological_features(persistence_diagrams)
    
    print("\nTopological Features Summary:")
    for key, value in features.items():
        if 'count' in key:
            print(f"  {key}: {int(value)}")
        else:
            print(f"  {key}: {value:.4f}")
    
    return analyzer, features

def demo_parameter_sensitivity():
    """Demonstrate parameter sensitivity analysis."""
    print("\n" + "=" * 60)
    print("DEMO 2: Parameter Sensitivity Analysis")
    print("=" * 60)
    
    # Test different window sizes
    window_sizes = [10, 20, 30]
    results = {}
    
    for window_size in window_sizes:
        print(f"\nTesting window size: {window_size}")
        
        analyzer = RobustTopologicalAnalyzer(symbol='BTC-USD', period='1d', interval='1m')
        data = analyzer.fetch_data()
        analyzer.preprocess_data()
        analyzer.create_time_delay_embedding(window_size=window_size, delay=1)
        persistence_diagrams = analyzer.compute_persistent_homology(max_dimension=2)
        features = analyzer.extract_topological_features(persistence_diagrams)
        
        results[window_size] = {
            'dim_0_count': features.get('dim_0_count', 0),
            'dim_1_count': features.get('dim_1_count', 0),
            'dim_0_mean_lifetime': features.get('dim_0_mean_lifetime', 0),
            'dim_1_mean_lifetime': features.get('dim_1_mean_lifetime', 0)
        }
    
    # Display results
    print("\nParameter Sensitivity Results:")
    print("Window Size | 0D Count | 1D Count | 0D Mean Life | 1D Mean Life")
    print("-" * 60)
    for window_size, result in results.items():
        print(f"{window_size:10d} | {result['dim_0_count']:8.0f} | {result['dim_1_count']:8.0f} | "
              f"{result['dim_0_mean_lifetime']:11.4f} | {result['dim_1_mean_lifetime']:11.4f}")
    
    return results

def demo_trading_strategy():
    """Demonstrate complete trading strategy."""
    print("\n" + "=" * 60)
    print("DEMO 3: Complete Trading Strategy")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = RobustTopologicalAnalyzer(symbol='BTC-USD', period='1d', interval='1m')
    
    # Complete pipeline
    print("Running complete analysis pipeline...")
    data = analyzer.fetch_data()
    analyzer.preprocess_data()
    analyzer.create_time_delay_embedding(window_size=20, delay=1)
    persistence_diagrams = analyzer.compute_persistent_homology(max_dimension=2)
    features = analyzer.extract_topological_features(persistence_diagrams)
    
    # Sliding window analysis
    print("Performing sliding window analysis...")
    feature_df = analyzer.sliding_window_analysis(window_size=50, step_size=5)
    
    if feature_df.empty:
        print("No feature data available")
        return None
    
    # Create trading signals
    print("Creating trading signals...")
    signal_data = analyzer.create_trading_signals(feature_df, lookforward=5)
    
    if signal_data.empty:
        print("No trading signals available")
        return None
    
    # Train model
    print("Training ML model...")
    model, accuracy, feature_importance = analyzer.train_ml_model(signal_data)
    
    if model is None:
        print("Model training failed")
        return None
    
    # Backtest strategy
    print("Backtesting strategy...")
    backtest_results = analyzer.backtest_strategy(signal_data, model, threshold=0.6)
    
    # Display results
    print("\nTrading Strategy Results:")
    print(f"  Model Accuracy: {accuracy:.4f}")
    print(f"  Total Return: {backtest_results.get('total_return', 0):.4f}")
    print(f"  Sharpe Ratio: {backtest_results.get('sharpe_ratio', 0):.4f}")
    print(f"  Win Rate: {backtest_results.get('win_rate', 0):.4f}")
    print(f"  Number of Trades: {backtest_results.get('num_trades', 0)}")
    
    return analyzer, backtest_results, feature_importance

def demo_confidence_threshold_analysis():
    """Demonstrate confidence threshold sensitivity."""
    print("\n" + "=" * 60)
    print("DEMO 4: Confidence Threshold Analysis")
    print("=" * 60)
    
    # Get the trained model from previous demo
    analyzer = RobustTopologicalAnalyzer(symbol='BTC-USD', period='1d', interval='1m')
    data = analyzer.fetch_data()
    analyzer.preprocess_data()
    analyzer.create_time_delay_embedding(window_size=20, delay=1)
    feature_df = analyzer.sliding_window_analysis(window_size=50, step_size=5)
    signal_data = analyzer.create_trading_signals(feature_df, lookforward=5)
    model, accuracy, _ = analyzer.train_ml_model(signal_data)
    
    if model is None:
        print("No model available for threshold analysis")
        return None
    
    # Test different confidence thresholds
    thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
    threshold_results = {}
    
    print("Testing different confidence thresholds...")
    for threshold in thresholds:
        print(f"  Testing threshold: {threshold}")
        results = analyzer.backtest_strategy(signal_data, model, threshold=threshold)
        threshold_results[threshold] = {
            'total_return': results.get('total_return', 0),
            'sharpe_ratio': results.get('sharpe_ratio', 0),
            'win_rate': results.get('win_rate', 0),
            'num_trades': results.get('num_trades', 0)
        }
    
    # Display results
    print("\nConfidence Threshold Analysis:")
    print("Threshold | Total Return | Sharpe Ratio | Win Rate | Num Trades")
    print("-" * 65)
    for threshold, result in threshold_results.items():
        print(f"{threshold:9.1f} | {result['total_return']:11.4f} | {result['sharpe_ratio']:11.4f} | "
              f"{result['win_rate']:8.4f} | {result['num_trades']:9.0f}")
    
    # Find optimal threshold
    best_threshold = max(threshold_results.keys(), 
                        key=lambda t: threshold_results[t]['sharpe_ratio'])
    print(f"\nOptimal threshold based on Sharpe ratio: {best_threshold}")
    
    return threshold_results

def demo_feature_importance_analysis():
    """Demonstrate feature importance analysis."""
    print("\n" + "=" * 60)
    print("DEMO 5: Feature Importance Analysis")
    print("=" * 60)
    
    # Get feature importance from previous demo
    analyzer = RobustTopologicalAnalyzer(symbol='BTC-USD', period='1d', interval='1m')
    data = analyzer.fetch_data()
    analyzer.preprocess_data()
    analyzer.create_time_delay_embedding(window_size=20, delay=1)
    feature_df = analyzer.sliding_window_analysis(window_size=50, step_size=5)
    signal_data = analyzer.create_trading_signals(feature_df, lookforward=5)
    model, accuracy, feature_importance = analyzer.train_ml_model(signal_data)
    
    if feature_importance is None or feature_importance.empty:
        print("No feature importance data available")
        return None
    
    print("Feature Importance Analysis:")
    print("\nTop 10 Most Important Features:")
    for i, (_, row) in enumerate(feature_importance.head(10).iterrows(), 1):
        print(f"  {i:2d}. {row['feature']:<35} {row['importance']:.4f}")
    
    # Feature categories
    dim0_features = feature_importance[feature_importance['feature'].str.contains('dim_0')]
    dim1_features = feature_importance[feature_importance['feature'].str.contains('dim_1')]
    
    print(f"\nFeature Category Summary:")
    print(f"  0D Features (Clusters): {len(dim0_features)} features")
    print(f"    - Average Importance: {dim0_features['importance'].mean():.4f}")
    print(f"    - Total Importance: {dim0_features['importance'].sum():.4f}")
    
    print(f"  1D Features (Loops): {len(dim1_features)} features")
    print(f"    - Average Importance: {dim1_features['importance'].mean():.4f}")
    print(f"    - Total Importance: {dim1_features['importance'].sum():.4f}")
    
    # Feature interpretation
    print(f"\nFeature Interpretation:")
    top_feature = feature_importance.iloc[0]['feature']
    if 'dim_1' in top_feature:
        print("  • 1D topological features (loops) are most predictive")
        print("  • This suggests cyclical patterns in price movements")
        print("  • Consider focusing on loop detection and analysis")
    elif 'dim_0' in top_feature:
        print("  • 0D topological features (clusters) are most predictive")
        print("  • This suggests price consolidation patterns")
        print("  • Consider focusing on cluster analysis")
    
    return feature_importance

def create_demo_visualization():
    """Create a comprehensive demo visualization."""
    print("\n" + "=" * 60)
    print("DEMO 6: Creating Comprehensive Visualization")
    print("=" * 60)
    
    # Run complete analysis
    analyzer = RobustTopologicalAnalyzer(symbol='BTC-USD', period='1d', interval='1m')
    data = analyzer.fetch_data()
    analyzer.preprocess_data()
    analyzer.create_time_delay_embedding(window_size=20, delay=1)
    persistence_diagrams = analyzer.compute_persistent_homology(max_dimension=2)
    feature_df = analyzer.sliding_window_analysis(window_size=50, step_size=5)
    signal_data = analyzer.create_trading_signals(feature_df, lookforward=5)
    model, accuracy, feature_importance = analyzer.train_ml_model(signal_data)
    backtest_results = analyzer.backtest_strategy(signal_data, model, threshold=0.6)
    
    # Create visualization
    print("Creating comprehensive visualization...")
    analyzer.visualize_results(feature_df, backtest_results, persistence_diagrams)
    print("Visualization saved to robust_btc_analysis.png")
    
    return analyzer

def main():
    """Run all demo functions."""
    print("BITCOIN TOPOLOGICAL PERSISTENCE ANALYSIS - INTERACTIVE DEMO")
    print("=" * 80)
    print("This demo showcases the key features of the topological analysis system.")
    print("Each demo section demonstrates different aspects of the analysis.")
    print()
    
    try:
        # Demo 1: Basic Analysis
        analyzer, features = demo_basic_analysis()
        
        # Demo 2: Parameter Sensitivity
        param_results = demo_parameter_sensitivity()
        
        # Demo 3: Trading Strategy
        strategy_results = demo_trading_strategy()
        
        # Demo 4: Confidence Threshold Analysis
        if strategy_results is not None:
            threshold_results = demo_confidence_threshold_analysis()
        
        # Demo 5: Feature Importance Analysis
        if strategy_results is not None:
            feature_importance = demo_feature_importance_analysis()
        
        # Demo 6: Visualization
        final_analyzer = create_demo_visualization()
        
        print("\n" + "=" * 80)
        print("DEMO COMPLETE!")
        print("=" * 80)
        print("All demonstrations have been completed successfully.")
        print("Key files generated:")
        print("  • robust_btc_analysis.png - Comprehensive visualization")
        print("  • Console output - Detailed analysis results")
        print()
        print("Next steps:")
        print("  1. Review the generated visualizations")
        print("  2. Experiment with different parameters")
        print("  3. Test on different time periods")
        print("  4. Consider implementing in a live trading system")
        
    except Exception as e:
        print(f"Demo encountered an error: {e}")
        print("Please check your internet connection and try again.")

if __name__ == "__main__":
    main()