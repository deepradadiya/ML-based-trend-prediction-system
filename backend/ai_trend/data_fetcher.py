"""
Data fetcher for AI trend prediction system.
Fetches OHLCV data from Binance public API.
"""
import logging
import requests
import pandas as pd
from typing import Optional
import time

logger = logging.getLogger(__name__)

class DataFetcher:
    """Fetches OHLCV data from Binance public API."""
    
    def __init__(self, base_url: str = "https://api.binance.com"):
        self.base_url = base_url
        self.session = requests.Session()
        
    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 100) -> Optional[pd.DataFrame]:
        """
        Fetch OHLCV data from Binance API.
        
        Args:
            symbol: Trading pair symbol (e.g., 'BTCUSDT')
            timeframe: Kline interval (e.g., '15m', '1h', '4h', '1d')
            limit: Number of klines to fetch (max 1000)
            
        Returns:
            DataFrame with OHLCV data or None if failed
        """
        try:
            logger.info(f"Fetching {limit} {timeframe} candles for {symbol}")
            
            # Binance API endpoint
            endpoint = f"{self.base_url}/api/v3/klines"
            
            params = {
                'symbol': symbol.upper(),
                'interval': timeframe,
                'limit': min(limit, 1000)  # Binance limit
            }
            
            response = self.session.get(endpoint, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            if not data:
                logger.error("No data received from Binance API")
                return None
            
            # Convert to DataFrame
            df = self._parse_klines_data(data)
            
            logger.info(f"Successfully fetched {len(df)} candles")
            return df
            
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {str(e)}")
            return None
        except Exception as e:
            logger.error(f"Error fetching data: {str(e)}")
            return None
    
    def _parse_klines_data(self, klines_data: list) -> pd.DataFrame:
        """
        Parse Binance klines data into DataFrame.
        
        Args:
            klines_data: Raw klines data from Binance API
            
        Returns:
            DataFrame with OHLCV columns
        """
        # Binance klines format:
        # [timestamp, open, high, low, close, volume, close_time, quote_volume, count, taker_buy_volume, taker_buy_quote_volume, ignore]
        
        df = pd.DataFrame(klines_data, columns=[
            'timestamp', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_volume', 'count', 'taker_buy_volume',
            'taker_buy_quote_volume', 'ignore'
        ])
        
        # Convert to appropriate types
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df['open'] = pd.to_numeric(df['open'])
        df['high'] = pd.to_numeric(df['high'])
        df['low'] = pd.to_numeric(df['low'])
        df['close'] = pd.to_numeric(df['close'])
        df['volume'] = pd.to_numeric(df['volume'])
        
        # Keep only OHLCV columns
        df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
        
        # Set timestamp as index
        df.set_index('timestamp', inplace=True)
        
        return df
    
    def test_connection(self) -> bool:
        """Test connection to Binance API."""
        try:
            endpoint = f"{self.base_url}/api/v3/ping"
            response = self.session.get(endpoint, timeout=5)
            response.raise_for_status()
            logger.info("Binance API connection successful")
            return True
        except Exception as e:
            logger.error(f"Binance API connection failed: {str(e)}")
            return False