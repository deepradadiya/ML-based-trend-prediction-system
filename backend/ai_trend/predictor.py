"""
Main prediction logic for AI-based trend prediction system.
"""
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any
from .model_loader import ModelLoader
from .features import FeatureEngineer
from .data_fetcher import DataFetcher

logger = logging.getLogger(__name__)

class TrendPredictor:
    """Main predictor class that orchestrates data fetching, feature engineering, and prediction."""
    
    def __init__(self):
        self.data_fetcher = DataFetcher()
        self.feature_engineer = FeatureEngineer()
        self.model_loader = ModelLoader()
        self.model = self.model_loader.load_model()
        
    def predict_trend(self, symbol: str, timeframe: str) -> Dict[str, Any]:
        """
        Predict market trend for given symbol and timeframe.
        
        Args:
            symbol: Trading pair symbol (e.g., 'BTCUSDT')
            timeframe: Timeframe for analysis (e.g., '15m', '1h')
            
        Returns:
            Dict containing trend prediction and confidence score
        """
        try:
            # Fetch OHLCV data
            logger.info(f"Fetching data for {symbol} on {timeframe}")
            df = self.data_fetcher.fetch_ohlcv(symbol, timeframe, limit=100)
            
            if df is None or len(df) < 50:
                raise ValueError("Insufficient data for prediction")
            
            # Generate features
            logger.info("Generating features")
            features_df = self.feature_engineer.generate_features(df)
            
            # Get latest 50 candles for prediction
            latest_features = features_df.tail(50)
            
            if len(latest_features) < 50:
                raise ValueError("Insufficient feature data for prediction")
            
            # Make prediction
            logger.info("Making prediction")
            prediction = self._make_prediction(latest_features)
            
            logger.info(f"Prediction completed: {prediction}")
            return prediction
            
        except Exception as e:
            logger.error(f"Error in trend prediction: {str(e)}")
            raise
    
    def _make_prediction(self, features_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Make prediction using loaded model.
        
        Args:
            features_df: DataFrame with engineered features
            
        Returns:
            Dict with trend and confidence
        """
        try:
            # Prepare features for model input
            feature_columns = ['rsi', 'ema_20', 'ema_50', 'macd', 'macd_signal', 'macd_histogram']
            X = features_df[feature_columns].values
            
            # Handle any remaining NaN values
            if np.isnan(X).any():
                logger.warning("NaN values found in features, using forward fill")
                X = pd.DataFrame(X).fillna(method='ffill').fillna(method='bfill').values
            
            # Make prediction
            if hasattr(self.model, 'predict'):
                # Real model prediction
                prediction = self.model.predict(X.reshape(1, -1))
                trend = "BULLISH" if prediction[0] > 0.5 else "BEARISH"
                confidence = float(prediction[0]) if prediction[0] > 0.5 else float(1 - prediction[0])
            else:
                # Dummy model prediction
                prediction = self.model.predict()
                trend = prediction['trend']
                confidence = prediction['confidence']
            
            return {
                "trend": trend,
                "confidence": round(confidence, 3)
            }
            
        except Exception as e:
            logger.error(f"Error making prediction: {str(e)}")
            raise