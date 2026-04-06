"""
Simple test script to verify the AI Trend Prediction API.
"""
import requests
import json

def test_api():
    """Test the prediction API endpoints."""
    base_url = "http://localhost:8000"
    
    print("🧪 Testing AI Trend Prediction API")
    print("=" * 50)
    
    # Test health endpoint
    try:
        response = requests.get(f"{base_url}/health")
        print(f"✅ Health Check: {response.json()}")
    except Exception as e:
        print(f"❌ Health Check Failed: {e}")
        return
    
    # Test model info
    try:
        response = requests.get(f"{base_url}/model-info")
        print(f"📊 Model Info: {response.json()}")
    except Exception as e:
        print(f"❌ Model Info Failed: {e}")
    
    # Test supported timeframes
    try:
        response = requests.get(f"{base_url}/supported-timeframes")
        timeframes = response.json()['timeframes']
        print(f"⏰ Supported Timeframes: {len(timeframes)} available")
    except Exception as e:
        print(f"❌ Timeframes Failed: {e}")
    
    # Test prediction
    test_cases = [
        {"symbol": "BTCUSDT", "timeframe": "15m"},
        {"symbol": "ETHUSDT", "timeframe": "1h"},
        {"symbol": "ADAUSDT", "timeframe": "4h"}
    ]
    
    for test_case in test_cases:
        try:
            response = requests.post(
                f"{base_url}/predict-trend",
                json=test_case,
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                result = response.json()
                print(f"🎯 {test_case['symbol']} {test_case['timeframe']}: {result['trend']} (confidence: {result['confidence']})")
            else:
                print(f"❌ {test_case['symbol']} {test_case['timeframe']}: HTTP {response.status_code}")
                
        except Exception as e:
            print(f"❌ {test_case['symbol']} {test_case['timeframe']}: {e}")
    
    print("\n✨ API testing completed!")

if __name__ == "__main__":
    test_api()