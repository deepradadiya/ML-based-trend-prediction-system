# AI Trend Prediction Backend

A backend module for AI-based trend prediction system that integrates with trading terminals to predict market trend direction (BULLISH or BEARISH) with confidence scores.

## Features

- **Market Trend Prediction**: Predicts BULLISH or BEARISH trends with confidence scores
- **Technical Analysis**: Computes RSI, EMA (20, 50), and MACD indicators
- **Binance Integration**: Fetches real-time OHLCV data from Binance public API
- **Model Flexibility**: Supports trained TensorFlow models or dummy model for testing
- **FastAPI Endpoint**: RESTful API for easy integration
- **Production Ready**: Comprehensive error handling and logging

## Project Structure

```
backend/
├── ai_trend/
│   ├── __init__.py          # Module initialization
│   ├── predictor.py         # Main prediction logic
│   ├── model_loader.py      # Model loading (trained or dummy)
│   ├── features.py          # Feature engineering (RSI, EMA, MACD)
│   ├── data_fetcher.py      # Binance API data fetching
│   └── api.py              # FastAPI endpoints
├── main.py                  # Server entry point
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the server:
```bash
python main.py
```

The API will be available at `http://localhost:8000`

## API Usage

### Predict Trend
```bash
POST /predict-trend
Content-Type: application/json

{
    "symbol": "BTCUSDT",
    "timeframe": "15m"
}
```

Response:
```json
{
    "trend": "BULLISH",
    "confidence": 0.82
}
```

### Other Endpoints
- `GET /` - API information
- `GET /health` - Health check
- `GET /supported-timeframes` - List supported timeframes
- `GET /model-info` - Model information

## Model System

### Trained Model
- Place your trained TensorFlow model as `model.h5` in the backend directory
- Model should accept feature array with shape `(1, 6)` containing: RSI, EMA_20, EMA_50, MACD, MACD_Signal, MACD_Histogram
- Model should output probability (0-1) where >0.5 = BULLISH, ≤0.5 = BEARISH

### Dummy Model
- Used when no trained model is available
- Returns random predictions for testing
- Confidence range: 0.6-0.9

## Supported Timeframes
- Minutes: 1m, 3m, 5m, 15m, 30m
- Hours: 1h, 2h, 4h, 6h, 8h, 12h
- Days: 1d, 3d
- Weeks: 1w
- Months: 1M

## Technical Indicators

### RSI (Relative Strength Index)
- Period: 14
- Range: 0-100
- Overbought: >70, Oversold: <30

### EMA (Exponential Moving Average)
- EMA 20: Short-term trend
- EMA 50: Medium-term trend

### MACD (Moving Average Convergence Divergence)
- MACD Line: 12 EMA - 26 EMA
- Signal Line: 9 EMA of MACD
- Histogram: MACD - Signal

## Error Handling

The system handles various error scenarios:
- API connection failures
- Insufficient data
- Invalid symbols/timeframes
- Model loading errors
- Feature calculation errors

## Logging

Comprehensive logging is implemented throughout the system:
- Info level: Normal operations
- Warning level: Non-critical issues
- Error level: Failures and exceptions

## Future Enhancements

The system is designed for easy extension:
- Replace dummy model with trained model
- Add more technical indicators
- Support multiple exchanges
- Implement caching
- Add backtesting capabilities

## Integration

This backend is designed to integrate with frontend dashboards and trading terminals. The API provides clean JSON responses suitable for web applications, mobile apps, or desktop trading software.