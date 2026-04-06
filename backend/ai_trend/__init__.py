"""
AI Trend Prediction Module

A backend module for AI-based trend prediction system that integrates 
with trading terminals to predict market trend direction.
"""

from .predictor import TrendPredictor
from .model_loader import ModelLoader, DummyModel
from .features import FeatureEngineer
from .data_fetcher import DataFetcher
from .api import app

__version__ = "1.0.0"
__all__ = [
    "TrendPredictor",
    "ModelLoader", 
    "DummyModel",
    "FeatureEngineer",
    "DataFetcher",
    "app"
]