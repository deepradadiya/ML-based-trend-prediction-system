"""
FastAPI endpoint for AI trend prediction system.
"""
import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any
from .predictor import TrendPredictor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Trend Prediction API",
    description="API for predicting market trend direction with confidence scores",
    version="1.0.0"
)

# Initialize predictor
predictor = TrendPredictor()

class PredictionRequest(BaseModel):
    """Request model for trend prediction."""
    symbol: str
    timeframe: str
    
    class Config:
        schema_extra = {
            "example": {
                "symbol": "BTCUSDT",
                "timeframe": "15m"
            }
        }

class PredictionResponse(BaseModel):
    """Response model for trend prediction."""
    trend: str
    confidence: float
    
    class Config:
        schema_extra = {
            "example": {
                "trend": "BULLISH",
                "confidence": 0.82
            }
        }

class ErrorResponse(BaseModel):
    """Error response model."""
    error: str
    detail: str

@app.get("/")
async def root():
    """Root endpoint."""
    return {"message": "AI Trend Prediction API", "version": "1.0.0"}

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "ai-trend-prediction"}

@app.post("/predict-trend", response_model=PredictionResponse)
async def predict_trend(request: PredictionRequest) -> Dict[str, Any]:
    """
    Predict market trend for given symbol and timeframe.
    
    Args:
        request: Prediction request with symbol and timeframe
        
    Returns:
        Prediction response with trend and confidence
        
    Raises:
        HTTPException: If prediction fails
    """
    try:
        logger.info(f"Received prediction request: {request.symbol} {request.timeframe}")
        
        # Validate inputs
        if not request.symbol or not request.timeframe:
            raise HTTPException(
                status_code=400,
                detail="Symbol and timeframe are required"
            )
        
        # Make prediction
        result = predictor.predict_trend(request.symbol, request.timeframe)
        
        logger.info(f"Prediction successful: {result}")
        return result
        
    except ValueError as e:
        logger.error(f"Validation error: {str(e)}")
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )

@app.get("/supported-timeframes")
async def get_supported_timeframes():
    """Get list of supported timeframes."""
    return {
        "timeframes": [
            "1m", "3m", "5m", "15m", "30m",
            "1h", "2h", "4h", "6h", "8h", "12h",
            "1d", "3d", "1w", "1M"
        ]
    }

@app.get("/model-info")
async def get_model_info():
    """Get information about the loaded model."""
    model_exists = predictor.model_loader.model_exists()
    return {
        "model_type": "trained" if model_exists else "dummy",
        "model_path": predictor.model_loader.model_path,
        "description": "Trained TensorFlow model" if model_exists else "Random dummy model for testing"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)