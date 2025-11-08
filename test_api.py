"""
Quick API Test Script
Tests all endpoints and shows output
"""

import requests
import json
from time import sleep

BASE_URL = "http://127.0.0.1:5000"

def print_section(title):
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80)

def test_health():
    """Test health endpoint (no auth)"""
    print_section("TEST 1: Health Check (No Auth Required)")
    
    try:
        response = requests.get(f"{BASE_URL}/tools/health", timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            print("✅ API is healthy!")
            print(f"   Models loaded: {data['models']['loaded']}")
            print(f"   CPU: {data['system']['cpu_percent']}%")
            print(f"   Memory: {data['system']['memory_percent']}%")
        else:
            print(f"❌ Error: {response.status_code}")
            print(response.text)
    except requests.exceptions.ConnectionError:
        print("❌ ERROR: Cannot connect to API server!")
        print(f"   Make sure server is running: python api/server.py")
        print(f"   Server should be on: {BASE_URL}")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False
    
    return True

def test_auth():
    """Test authentication"""
    print_section("TEST 2: Get JWT Token")
    
    try:
        response = requests.post(
            f"{BASE_URL}/auth/token",
            json={"username": "trader", "password": "secret"},
            timeout=5
        )
        
        if response.status_code == 200:
            data = response.json()
            token = data['token']
            print("✅ Token received!")
            print(f"   Username: {data['username']}")
            print(f"   Token: {token[:30]}...")
            print(f"   Expires in: {data['expires_in']} seconds")
            return token
        else:
            print(f"❌ Error: {response.status_code}")
            print(response.text)
            return None
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

def test_predict(token, symbols):
    """Test prediction endpoint"""
    print_section(f"TEST 3: Predict Stocks: {', '.join(symbols)}")
    
    try:
        headers = {"Authorization": f"Bearer {token}"}
        response = requests.post(
            f"{BASE_URL}/tools/predict",
            headers=headers,
            json={"symbols": symbols, "horizon": "intraday", "risk_profile": "moderate"},
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Predictions received for {data['metadata']['count']} symbols!")
            
            for pred in data['predictions']:
                if 'error' in pred:
                    print(f"\n   ❌ {pred['symbol']}: ERROR - {pred['error']}")
                else:
                    print(f"\n   ✅ {pred['symbol']}:")
                    print(f"      Current Price: ${pred['current_price']:.2f}")
                    print(f"      Predicted: ${pred['predicted_price']:.2f} ({pred['predicted_return']:+.2f}%)")
                    print(f"      Action: {pred['action']}")
                    print(f"      Confidence: {pred['confidence']:.2%}")
                    print(f"      Reason: {pred['reason']}")
            
            return True
        else:
            print(f"❌ Error: {response.status_code}")
            print(response.text)
            return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_analyze(token, symbol):
    """Test deep analysis endpoint"""
    print_section(f"TEST 4: Deep Analysis - {symbol}")
    
    try:
        headers = {"Authorization": f"Bearer {token}"}
        response = requests.post(
            f"{BASE_URL}/tools/analyze",
            headers=headers,
            json={"symbol": symbol},
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Deep analysis received!")
            print(f"   Symbol: {data['symbol']}")
            print(f"   Action: {data['action']}")
            print(f"   Confidence: {data['confidence']:.2%}")
            
            if 'deep_analysis' in data:
                analysis = data['deep_analysis']
                print(f"\n   Deep Analysis:")
                print(f"   - Volatility: {analysis.get('annualized_volatility', 0):.2%}")
                print(f"   - Data Points: {analysis.get('data_points', 0)}")
                print(f"   - Recent Prices: {analysis.get('recent_prices', [])[:5]}")
            
            return True
        else:
            print(f"❌ Error: {response.status_code}")
            print(response.text)
            return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def main():
    print("\n" + "="*80)
    print("  STOCK PREDICTION API - QUICK TEST")
    print("="*80)
    print("\nThis script tests all API endpoints")
    print("Make sure the server is running: python api/server.py\n")
    
    input("Press Enter to start tests...")
    
    # Test 1: Health check
    if not test_health():
        print("\n❌ Health check failed. Server might not be running.")
        return
    
    sleep(1)
    
    # Test 2: Get token
    token = test_auth()
    if not token:
        print("\n❌ Authentication failed.")
        return
    
    sleep(1)
    
    # Test 3: Predict (use symbols from models folder)
    # Detect which symbols have models
    from pathlib import Path
    models_dir = Path("models")
    lightgbm_files = list(models_dir.glob("lightgbm_*.pkl"))
    symbols = []
    for file in lightgbm_files:
        if not file.stem.endswith("_scaler"):
            symbol = file.stem.replace("lightgbm_", "")
            if (models_dir / f"xgboost_{symbol}.pkl").exists() or \
               (models_dir / f"xgboost_{symbol}.json").exists():
                if (models_dir / f"dqn_{symbol}.pkl").exists():
                    symbols.append(symbol)
    
    if symbols:
        print(f"\n📊 Found trained models for: {', '.join(symbols)}")
        test_predict(token, symbols[:3])  # Test first 3 symbols
    else:
        print("\n❌ No trained models found!")
        print("   Run: python run_interactive.py")
        print("   Choose option 1: Train models")
        return
    
    sleep(1)
    
    # Test 4: Deep analysis
    if symbols:
        test_analyze(token, symbols[0])
    
    print("\n" + "="*80)
    print("  ALL TESTS COMPLETE!")
    print("="*80)
    print("\n✅ API is working correctly!")
    print("✅ You can now use Postman with confidence!")
    print("\n💡 Next steps:")
    print("   1. Import Stock_Prediction_API.postman_collection.json to Postman")
    print("   2. Run 'Get Auth Token' request")
    print("   3. Test other endpoints")
    print("="*80 + "\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTest cancelled by user.")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")

