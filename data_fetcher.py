"""
Data Fetcher Module for Hurst Exponent Analysis
==============================================

This module provides functionality to fetch OHLC data from various sources
for Hurst exponent analysis and regime detection.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
import time
from typing import Optional, List, Dict, Union

class DataFetcher:
    """
    Fetch and prepare market data for Hurst exponent analysis.
    """
    
    def __init__(self):
        self.supported_intervals = ['1m', '2m', '5m', '15m', '30m', '60m', '90m', '1h', '1d', '5d', '1wk', '1mo', '3mo']
        self.cache = {}
        
    def fetch_yahoo_data(self, symbol: str, period: str = "1y", interval: str = "1d", 
                        start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Fetch data from Yahoo Finance.
        
        Parameters:
        -----------
        symbol : str
            Stock symbol (e.g., 'AAPL', 'MSFT', '^NSEI' for Nifty 50)
        period : str
            Period to fetch ('1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'ytd', 'max')
        interval : str
            Data interval ('1m', '2m', '5m', '15m', '30m', '60m', '90m', '1h', '1d', '5d', '1wk', '1mo', '3mo')
        start_date : str, optional
            Start date in 'YYYY-MM-DD' format
        end_date : str, optional
            End date in 'YYYY-MM-DD' format
            
        Returns:
        --------
        df : pd.DataFrame
            OHLC data with datetime index
        """
        try:
            ticker = yf.Ticker(symbol)
            
            if start_date and end_date:
                df = ticker.history(start=start_date, end=end_date, interval=interval)
            else:
                df = ticker.history(period=period, interval=interval)
            
            if df.empty:
                raise ValueError(f"No data found for symbol {symbol}")
            
            # Clean column names
            df.columns = [col.lower().replace(' ', '_') for col in df.columns]
            
            # Add returns
            df['returns'] = df['close'].pct_change()
            df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
            
            # Remove NaN values
            df = df.dropna()
            
            return df
            
        except Exception as e:
            print(f"Error fetching data for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    def fetch_indian_stocks(self, symbols: List[str], period: str = "1y", 
                           interval: str = "1d") -> Dict[str, pd.DataFrame]:
        """
        Fetch data for Indian stocks.
        
        Parameters:
        -----------
        symbols : list
            List of Indian stock symbols (e.g., ['RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS'])
        period : str
            Period to fetch
        interval : str
            Data interval
            
        Returns:
        --------
        data_dict : dict
            Dictionary with symbol as key and DataFrame as value
        """
        data_dict = {}
        
        for symbol in symbols:
            print(f"Fetching data for {symbol}...")
            df = self.fetch_yahoo_data(symbol, period=period, interval=interval)
            
            if not df.empty:
                data_dict[symbol] = df
                time.sleep(0.1)  # Rate limiting
            else:
                print(f"Failed to fetch data for {symbol}")
        
        return data_dict
    
    def fetch_nifty_data(self, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
        """
        Fetch Nifty 50 index data.
        
        Parameters:
        -----------
        period : str
            Period to fetch
        interval : str
            Data interval
            
        Returns:
        --------
        df : pd.DataFrame
            Nifty 50 OHLC data
        """
        return self.fetch_yahoo_data('^NSEI', period=period, interval=interval)
    
    def fetch_bank_nifty_data(self, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
        """
        Fetch Bank Nifty index data.
        
        Parameters:
        -----------
        period : str
            Period to fetch
        interval : str
            Data interval
            
        Returns:
        --------
        df : pd.DataFrame
            Bank Nifty OHLC data
        """
        return self.fetch_yahoo_data('^NSEBANK', period=period, interval=interval)
    
    def get_sample_indian_stocks(self) -> List[str]:
        """
        Get a sample list of major Indian stocks.
        
        Returns:
        --------
        symbols : list
            List of Indian stock symbols
        """
        return [
            'RELIANCE.NS',    # Reliance Industries
            'TCS.NS',         # Tata Consultancy Services
            'HDFCBANK.NS',    # HDFC Bank
            'INFY.NS',        # Infosys
            'HINDUNILVR.NS',  # Hindustan Unilever
            'ITC.NS',         # ITC Limited
            'KOTAKBANK.NS',   # Kotak Mahindra Bank
            'BHARTIARTL.NS',  # Bharti Airtel
            'LT.NS',          # Larsen & Toubro
            'ASIANPAINT.NS',  # Asian Paints
            'MARUTI.NS',      # Maruti Suzuki
            'AXISBANK.NS',    # Axis Bank
            'SUNPHARMA.NS',   # Sun Pharmaceutical
            'NESTLEIND.NS',   # Nestle India
            'ULTRACEMCO.NS'   # UltraTech Cement
        ]
    
    def prepare_data_for_hurst(self, df: pd.DataFrame, 
                              return_type: str = 'log_returns') -> pd.Series:
        """
        Prepare data for Hurst exponent calculation.
        
        Parameters:
        -----------
        df : pd.DataFrame
            OHLC data
        return_type : str
            Type of returns to use ('returns', 'log_returns', 'close')
            
        Returns:
        --------
        series : pd.Series
            Prepared time series for Hurst calculation
        """
        if return_type == 'log_returns':
            return df['log_returns']
        elif return_type == 'returns':
            return df['returns']
        elif return_type == 'close':
            return df['close']
        else:
            raise ValueError(f"Unknown return_type: {return_type}")
    
    def resample_data(self, df: pd.DataFrame, freq: str) -> pd.DataFrame:
        """
        Resample data to different frequency.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Original OHLC data
        freq : str
            New frequency ('1H', '4H', '1D', '1W', '1M')
            
        Returns:
        --------
        resampled_df : pd.DataFrame
            Resampled OHLC data
        """
        # Resample OHLC data
        resampled = df.resample(freq).agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }).dropna()
        
        # Recalculate returns
        resampled['returns'] = resampled['close'].pct_change()
        resampled['log_returns'] = np.log(resampled['close'] / resampled['close'].shift(1))
        
        return resampled.dropna()
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict:
        """
        Get summary statistics for the data.
        
        Parameters:
        -----------
        df : pd.DataFrame
            OHLC data
            
        Returns:
        --------
        summary : dict
            Summary statistics
        """
        summary = {
            'start_date': df.index.min(),
            'end_date': df.index.max(),
            'total_periods': len(df),
            'mean_return': df['returns'].mean(),
            'std_return': df['returns'].std(),
            'sharpe_ratio': df['returns'].mean() / df['returns'].std() * np.sqrt(252),
            'max_drawdown': self._calculate_max_drawdown(df['close']),
            'volatility': df['returns'].std() * np.sqrt(252)
        }
        
        return summary
    
    def _calculate_max_drawdown(self, prices: pd.Series) -> float:
        """Calculate maximum drawdown."""
        peak = prices.expanding().max()
        drawdown = (prices - peak) / peak
        return drawdown.min()
    
    def save_data(self, df: pd.DataFrame, filename: str):
        """
        Save data to CSV file.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Data to save
        filename : str
            Filename to save to
        """
        df.to_csv(filename)
        print(f"Data saved to {filename}")
    
    def load_data(self, filename: str) -> pd.DataFrame:
        """
        Load data from CSV file.
        
        Parameters:
        -----------
        filename : str
            Filename to load from
            
        Returns:
        --------
        df : pd.DataFrame
            Loaded data
        """
        df = pd.read_csv(filename, index_col=0, parse_dates=True)
        return df


class MultiTimeframeAnalyzer:
    """
    Analyze Hurst exponent across multiple timeframes.
    """
    
    def __init__(self, data_fetcher: DataFetcher):
        self.data_fetcher = data_fetcher
        self.timeframes = {
            '1min': '1m',
            '5min': '5m',
            '15min': '15m',
            '30min': '30m',
            '1hour': '1h',
            '1day': '1d',
            '1week': '1wk'
        }
    
    def fetch_multi_timeframe_data(self, symbol: str, period: str = "1y") -> Dict[str, pd.DataFrame]:
        """
        Fetch data across multiple timeframes.
        
        Parameters:
        -----------
        symbol : str
            Stock symbol
        period : str
            Period to fetch
            
        Returns:
        --------
        multi_data : dict
            Dictionary with timeframe as key and DataFrame as value
        """
        multi_data = {}
        
        for tf_name, tf_interval in self.timeframes.items():
            print(f"Fetching {tf_name} data for {symbol}...")
            df = self.data_fetcher.fetch_yahoo_data(symbol, period=period, interval=tf_interval)
            
            if not df.empty:
                multi_data[tf_name] = df
                time.sleep(0.1)  # Rate limiting
            else:
                print(f"Failed to fetch {tf_name} data for {symbol}")
        
        return multi_data


if __name__ == "__main__":
    # Example usage
    print("Data Fetcher Module")
    print("==================")
    
    # Initialize data fetcher
    fetcher = DataFetcher()
    
    # Fetch Nifty 50 data
    print("Fetching Nifty 50 data...")
    nifty_data = fetcher.fetch_nifty_data(period="6mo", interval="1d")
    
    if not nifty_data.empty:
        print(f"Nifty data shape: {nifty_data.shape}")
        print(f"Date range: {nifty_data.index.min()} to {nifty_data.index.max()}")
        
        # Get summary
        summary = fetcher.get_data_summary(nifty_data)
        print(f"\nData Summary:")
        for key, value in summary.items():
            print(f"{key}: {value}")
        
        # Prepare data for Hurst analysis
        returns = fetcher.prepare_data_for_hurst(nifty_data, return_type='log_returns')
        print(f"\nReturns series length: {len(returns)}")
        print(f"Returns mean: {returns.mean():.6f}")
        print(f"Returns std: {returns.std():.6f}")
    
    # Test multi-timeframe analysis
    print("\nTesting multi-timeframe analysis...")
    analyzer = MultiTimeframeAnalyzer(fetcher)
    multi_data = analyzer.fetch_multi_timeframe_data('^NSEI', period="3mo")
    
    print(f"Fetched timeframes: {list(multi_data.keys())}")
    for tf, df in multi_data.items():
        print(f"{tf}: {len(df)} periods")