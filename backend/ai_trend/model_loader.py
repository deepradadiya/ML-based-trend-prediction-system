"""
Model loader for AI trend prediction system.
Loads trained model if available, otherwise uses dummy model.
"""
import os
import logging
import random
from typing import Dict, Any, Union

logger = logging.getLogger(__name__)

try:
    import tensorflow as tf
    from tensorflow import keras
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    logger.warning("TensorFlow not available, will use dummy model only")

class DummyModel:
    """Dummy model that returns random predictions for testing."""
    
    def predict(self) -> Dict[str, Any]:
        """
        Generate random prediction for testing purposes.
        
        Returns:
            Dict with random trend and confidence
        """
        trend = random.choice(["BULLISH", "BEARISH"])
        confidence = round(random.uniform(0.6, 0.9), 3)
        
        logger.info(f"Dummy model prediction: {trend} with confidence {confidence}")
        return {
            "trend": trend,
            "confidence": confidence
        }

class ModelLoader:
    """Loads trained model or falls back to dummy model."""
    
    def __init__(self, model_path: str = "model.h5"):
        self.model_path = model_path
        
    def load_model(self) -> Union[Any, DummyModel]:
        """
        Load trained model if available, otherwise return dummy model.
        
        Returns:
            Loaded model or DummyModel instance
        """
        if os.path.exists(self.model_path) and TENSORFLOW_AVAILABLE:
            try:
                logger.info(f"Loading trained model from {self.model_path}")
                model = keras.models.load_model(self.model_path)
                logger.info("Trained model loaded successfully")
                return model
            except Exception as e:
                logger.error(f"Failed to load trained model: {str(e)}")
                logger.info("Falling back to dummy model")
                return DummyModel()
        else:
            if not os.path.exists(self.model_path):
                logger.info(f"Model file {self.model_path} not found")
            if not TENSORFLOW_AVAILABLE:
                logger.info("TensorFlow not available")
            logger.info("Using dummy model")
            return DummyModel()
    
    def model_exists(self) -> bool:
        """Check if trained model file exists."""
        return os.path.exists(self.model_path) and TENSORFLOW_AVAILABLE