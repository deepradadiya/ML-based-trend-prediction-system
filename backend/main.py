"""
Main entry point for AI Trend Prediction API server.
"""
import uvicorn
from ai_trend.api import app

if __name__ == "__main__":
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8000,
        log_level="info"
    )