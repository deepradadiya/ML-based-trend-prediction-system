"""
Feature engineering for AI trend prediction system.
Computes technical indicators: RSI, EMA, MACD.
"""
import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

try:
    import ta
    TA_AVAILABLE = True
except ImportError:
    TA_AVAILABLE = False
    logger.warning("ta library not available, using manual implementations")

class FeatureEngineer:
    """Generates technical analysis features from OHLCV data."""
    
    def generate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate technical analysis features from OHLCV data.
        
        Args:
            df: DataFrame with OHLCV columns
            
        Returns:
            DataFrame with original data plus technical indicators
        """
        try:
            logger.info("Generating technical indicators")
            
            # Create copy to avoid modifying original
            features_df = df.copy()
            
            if TA_AVAILABLE:
                # Use ta library for indicators
                features_df['rsi'] = ta.momentum.RSIIndicator(
                    close=df['close'], window=14
                ).rsi()
                
                features_df['ema_20'] = ta.trend.EMAIndicator(
                    close=df['close'], window=20
                ).ema_indicator()
                
                features_df['ema_50'] = ta.trend.EMAIndicator(
                    close=df['close'], window=50
                ).ema_indicator()
                
                macd = ta.trend.MACD(close=df['close'])
                features_df['macd'] = macd.macd()
                features_df['macd_signal'] = macd.macd_signal()
                features_df['macd_histogram'] = macd.macd_diff()
                
            else:
                # Manual implementations
                features_df['rsi'] = self._calculate_rsi(df['close'], 14)
                features_df['ema_20'] = self._calculate_ema(df['close'], 20)
                features_df['ema_50'] = self._calculate_ema(df['close'], 50)
                
                macd_line, signal_line, histogram = self._calculate_macd(df['close'])
                features_df['macd'] = macd_line
                features_df['macd_signal'] = signal_line
                features_df['macd_histogram'] = histogram
            
            # Clean NaN values
            features_df = self._clean_nan_values(features_df)
            
            logger.info(f"Generated features for {len(features_df)} rows")
            return features_df
            
        except Exception as e:
            logger.error(f"Error generating features: {str(e)}")
            raise
    
    def _calculate_rsi(self, prices: pd.Series, window: int = 14) -> pd.Series:
        """Calculate RSI manually."""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_ema(self, prices: pd.Series, window: int) -> pd.Series:
        """Calculate EMA manually."""
        return prices.ewm(span=window).mean()
    
    def _calculate_macd(self, prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
        """Calculate MACD manually."""
        ema_fast = self._calculate_ema(prices, fast)
        ema_slow = self._calculate_ema(prices, slow)
        macd_line = ema_fast - ema_slow
        signal_line = self._calculate_ema(macd_line, signal)
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram
    
    def _clean_nan_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean NaN values from features."""
        # Forward fill then backward fill
        df_cleaned = df.fillna(method='ffill').fillna(method='bfill')
        
        # If still NaN, drop those rows
        initial_rows = len(df_cleaned)
        df_cleaned = df_cleaned.dropna()
        
        if len(df_cleaned) < initial_rows:
            logger.warning(f"Dropped {initial_rows - len(df_cleaned)} rows with NaN values")
        
        return df_cleaned