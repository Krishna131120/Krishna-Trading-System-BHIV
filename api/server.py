"""
MCP-Style API Server for Stock Prediction
Flask-based REST API with JWT auth and rate limiting
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from functools import wraps
import jwt
import json
import time
from datetime import datetime, timedelta
from typing import Dict, List
import threading
import logging
from pathlib import Path

# Import our MCP adapter
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.mcp_adapter import MCPPredictionAdapter
from core.utils import setup_logger
import config_api

# Setup
app = Flask(__name__)
app.config['SECRET_KEY'] = config_api.JWT_SECRET_KEY

if config_api.ENABLE_CORS:
    CORS(app, origins=config_api.ALLOWED_ORIGINS)

logger = setup_logger(__name__, "api_server.log")

# Global instances
mcp_adapter = MCPPredictionAdapter()
prediction_cache = {}  # {symbol: {prediction, timestamp}}
cache_lock = threading.Lock()

# Rate limiting storage
request_counts = {}  # {ip: {minute: count, hour: count, last_reset_min, last_reset_hour}}
rate_limit_lock = threading.Lock()


# ============================================================================
# AUTHENTICATION
# ============================================================================

def generate_token(username: str, expires_hours: int = 24) -> str:
    """Generate JWT token"""
    payload = {
        'username': username,
        'exp': datetime.utcnow() + timedelta(hours=expires_hours),
        'iat': datetime.utcnow()
    }
    return jwt.encode(payload, config_api.JWT_SECRET_KEY, algorithm=config_api.JWT_ALGORITHM)


def verify_token(token: str) -> Dict:
    """Verify JWT token"""
    try:
        payload = jwt.decode(token, config_api.JWT_SECRET_KEY, algorithms=[config_api.JWT_ALGORITHM])
        return {"valid": True, "username": payload['username']}
    except jwt.ExpiredSignatureError:
        return {"valid": False, "error": "Token expired"}
    except jwt.InvalidTokenError:
        return {"valid": False, "error": "Invalid token"}


def require_auth(f):
    """Decorator to require JWT authentication"""
    @wraps(f)
    def decorated(*args, **kwargs):
        # Get token from header
        auth_header = request.headers.get('Authorization')
        
        if not auth_header:
            return jsonify({"error": "No authorization token provided"}), 401
        
        # Extract token (format: "Bearer <token>")
        parts = auth_header.split()
        if len(parts) != 2 or parts[0].lower() != 'bearer':
            return jsonify({"error": "Invalid authorization header format"}), 401
        
        token = parts[1]
        
        # Verify token
        result = verify_token(token)
        
        if not result['valid']:
            return jsonify({"error": result.get('error', 'Invalid token')}), 401
        
        # Store username in request context
        request.username = result['username']
        
        return f(*args, **kwargs)
    
    return decorated


# ============================================================================
# RATE LIMITING
# ============================================================================

def check_rate_limit(ip: str) -> tuple:
    """
    Check if IP is within rate limits
    Returns: (allowed: bool, message: str)
    """
    with rate_limit_lock:
        now = time.time()
        
        if ip not in request_counts:
            request_counts[ip] = {
                'minute': 0,
                'hour': 0,
                'last_reset_min': now,
                'last_reset_hour': now
            }
        
        counts = request_counts[ip]
        
        # Reset minute counter if needed
        if now - counts['last_reset_min'] >= 60:
            counts['minute'] = 0
            counts['last_reset_min'] = now
        
        # Reset hour counter if needed
        if now - counts['last_reset_hour'] >= 3600:
            counts['hour'] = 0
            counts['last_reset_hour'] = now
        
        # Check limits
        if counts['minute'] >= config_api.RATE_LIMIT_PER_MINUTE:
            return False, "Rate limit exceeded: max requests per minute"
        
        if counts['hour'] >= config_api.RATE_LIMIT_PER_HOUR:
            return False, "Rate limit exceeded: max requests per hour"
        
        # Increment counts
        counts['minute'] += 1
        counts['hour'] += 1
        
        return True, "OK"


def rate_limit(f):
    """Decorator for rate limiting"""
    @wraps(f)
    def decorated(*args, **kwargs):
        ip = request.remote_addr
        allowed, message = check_rate_limit(ip)
        
        if not allowed:
            return jsonify({"error": message}), 429
        
        return f(*args, **kwargs)
    
    return decorated


# ============================================================================
# INPUT VALIDATION
# ============================================================================

def validate_symbols(symbols: List[str]) -> tuple:
    """Validate symbol list"""
    if not symbols:
        return False, "No symbols provided"
    
    if len(symbols) > config_api.BATCH_SIZE:
        return False, f"Too many symbols (max: {config_api.BATCH_SIZE})"
    
    # Basic validation: alphanumeric + dots
    for symbol in symbols:
        if not all(c.isalnum() or c in ['.', '-'] for c in symbol):
            return False, f"Invalid symbol format: {symbol}"
    
    return True, "OK"


def validate_horizon(horizon: str) -> bool:
    """Validate prediction horizon"""
    valid_horizons = ['intraday', 'short', 'long']
    return horizon.lower() in valid_horizons


def validate_risk_profile(risk_profile: str) -> bool:
    """Validate risk profile"""
    valid_profiles = ['conservative', 'moderate', 'aggressive']
    return risk_profile.lower() in valid_profiles


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.route('/auth/token', methods=['POST'])
@rate_limit
def get_token():
    """
    Generate JWT token
    POST /auth/token
    Body: {"username": "user", "password": "pass"}
    """
    data = request.get_json()
    
    if not data or 'username' not in data or 'password' not in data:
        return jsonify({"error": "Username and password required"}), 400
    
    # Simple authentication (in production, check against database)
    # For now, accept any username/password for demo
    username = data['username']
    
    token = generate_token(username)
    
    return jsonify({
        "token": token,
        "expires_in": config_api.JWT_EXPIRATION_HOURS * 3600,
        "username": username
    })


@app.route('/tools/predict', methods=['POST'])
@require_auth
@rate_limit
def predict():
    """
    Generate predictions for given symbols
    POST /tools/predict
    Body: {
        "symbols": ["AAPL", "MSFT"],
        "horizon": "intraday",
        "risk_profile": "moderate"
    }
    """
    start_time = time.time()
    
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({"error": "Request body required"}), 400
        
        # Extract parameters
        symbols = data.get('symbols', [])
        horizon = data.get('horizon', 'intraday')
        risk_profile = data.get('risk_profile', 'moderate')
        
        # Validate inputs
        valid, message = validate_symbols(symbols)
        if not valid:
            return jsonify({"error": message}), 400
        
        if not validate_horizon(horizon):
            return jsonify({"error": f"Invalid horizon: {horizon}"}), 400
        
        if not validate_risk_profile(risk_profile):
            return jsonify({"error": f"Invalid risk_profile: {risk_profile}"}), 400
        
        # Generate predictions
        predictions = mcp_adapter.predict_batch(symbols, horizon, risk_profile)
        
        # Build response
        response = {
            "predictions": predictions,
            "metadata": {
                "count": len(predictions),
                "horizon": horizon,
                "risk_profile": risk_profile,
                "timestamp": datetime.now().isoformat()
            }
        }
        
        # Log request
        duration_ms = (time.time() - start_time) * 1000
        mcp_adapter.log_request('/tools/predict', data, response, duration_ms)
        
        logger.info(f"Prediction request: {len(symbols)} symbols, {duration_ms:.2f}ms")
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Error in /tools/predict: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route('/tools/scan_all', methods=['POST'])
@require_auth
@rate_limit
def scan_all():
    """
    Scan universe of stocks and return shortlist
    POST /tools/scan_all
    Body: {
        "symbols": ["AAPL", "MSFT", ...],  # Optional, uses defaults if not provided
        "min_confidence": 0.5
    }
    """
    start_time = time.time()
    
    try:
        data = request.get_json() or {}
        
        symbols = data.get('symbols')
        min_confidence = data.get('min_confidence', 0.5)
        
        # Validate min_confidence
        if not isinstance(min_confidence, (int, float)) or not (0 <= min_confidence <= 1):
            return jsonify({"error": "min_confidence must be between 0 and 1"}), 400
        
        # Run scan
        results = mcp_adapter.scan_all(symbols, min_confidence)
        
        # Log request
        duration_ms = (time.time() - start_time) * 1000
        mcp_adapter.log_request('/tools/scan_all', data, results, duration_ms)
        
        logger.info(f"Scan request: {results['total_scanned']} symbols, {duration_ms:.2f}ms")
        
        return jsonify(results)
        
    except Exception as e:
        logger.error(f"Error in /tools/scan_all: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route('/tools/analyze', methods=['POST'])
@require_auth
@rate_limit
def analyze():
    """
    Deep analysis of custom ticker
    POST /tools/analyze
    Body: {"symbol": "AAPL"}
    """
    start_time = time.time()
    
    try:
        data = request.get_json()
        
        if not data or 'symbol' not in data:
            return jsonify({"error": "Symbol required"}), 400
        
        symbol = data['symbol']
        
        # Validate symbol
        valid, message = validate_symbols([symbol])
        if not valid:
            return jsonify({"error": message}), 400
        
        # Run deep analysis
        result = mcp_adapter.analyze_custom(symbol)
        
        # Log request
        duration_ms = (time.time() - start_time) * 1000
        mcp_adapter.log_request('/tools/analyze', data, result, duration_ms)
        
        logger.info(f"Analyze request: {symbol}, {duration_ms:.2f}ms")
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Error in /tools/analyze: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route('/tools/feedback', methods=['POST'])
@require_auth
@rate_limit
def feedback():
    """
    Human-in-the-Loop Feedback for DQN Agent
    POST /tools/feedback
    Body: {
        "symbol": "RPOWER.NS",
        "predicted_action": "LONG",
        "user_feedback": "correct",
        "prediction_timestamp": "2025-11-07T10:00:00" (optional)
    }
    """
    start_time = time.time()
    
    try:
        data = request.get_json()
        
        # Validate required fields
        if not data:
            return jsonify({"error": "Request body required"}), 400
        
        symbol = data.get('symbol')
        predicted_action = data.get('predicted_action')
        user_feedback = data.get('user_feedback')
        prediction_timestamp = data.get('prediction_timestamp')
        
        if not all([symbol, predicted_action, user_feedback]):
            return jsonify({
                "error": "Missing required fields: symbol, predicted_action, user_feedback"
            }), 400
        
        # Validate symbol
        valid, message = validate_symbols([symbol])
        if not valid:
            return jsonify({"error": message}), 400
        
        # Process feedback through MCP adapter
        result = mcp_adapter.process_feedback(
            symbol=symbol,
            predicted_action=predicted_action,
            user_feedback=user_feedback,
            prediction_timestamp=prediction_timestamp
        )
        
        # Log request
        duration_ms = (time.time() - start_time) * 1000
        mcp_adapter.log_request('/tools/feedback', data, result, duration_ms)
        
        logger.info(f"Feedback request: {symbol}, action={predicted_action}, feedback={user_feedback}, {duration_ms:.2f}ms")
        
        # Return appropriate status code
        if result.get('status') == 'error':
            return jsonify(result), 400
        elif result.get('status') == 'disabled':
            return jsonify(result), 403
        else:
            return jsonify(result), 200
        
    except Exception as e:
        logger.error(f"Error in /tools/feedback: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route('/tools/health', methods=['GET'])
def health():
    """
    Health check endpoint
    GET /tools/health
    """
    try:
        health_data = mcp_adapter.get_health()
        return jsonify(health_data)
        
    except Exception as e:
        logger.error(f"Error in /tools/health: {e}", exc_info=True)
        return jsonify({
            "status": "unhealthy",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }), 500


@app.route('/', methods=['GET'])
def root():
    """Root endpoint with API info"""
    return jsonify({
        "name": "Stock Prediction MCP API",
        "version": "2.0",
        "endpoints": {
            "POST /auth/token": "Get JWT token",
            "POST /tools/predict": "Generate predictions for symbols",
            "POST /tools/scan_all": "Scan and rank stocks",
            "POST /tools/analyze": "Deep analysis of a ticker",
            "GET /tools/health": "System health check"
        },
        "docs": "See README for detailed API documentation",
        "timestamp": datetime.now().isoformat()
    })


# ============================================================================
# CONTINUOUS PREDICTION ENGINE
# ============================================================================

class ContinuousPredictionEngine:
    """
    Background thread that continuously fetches new prices and generates predictions
    """
    
    def __init__(self, symbols: List[str], interval_minutes: int = 5):
        self.symbols = symbols
        self.interval_minutes = interval_minutes
        self.running = False
        self.thread = None
        self.iteration_count = 0
        
        logger.info(f"Continuous Engine initialized: {len(symbols)} symbols, {interval_minutes}min interval")
    
    def start(self):
        """Start the continuous prediction loop"""
        if self.running:
            logger.warning("Engine already running")
            return
        
        self.running = True
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()
        logger.info("Continuous prediction engine started")
    
    def stop(self):
        """Stop the continuous prediction loop"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=5)
        logger.info("Continuous prediction engine stopped")
    
    def _run_loop(self):
        """Main prediction loop"""
        while self.running:
            try:
                self.iteration_count += 1
                iteration_start = time.time()
                
                logger.info(f"="*80)
                logger.info(f"ITERATION #{self.iteration_count} - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                logger.info(f"="*80)
                
                # Generate predictions for all symbols
                predictions = mcp_adapter.predict_batch(self.symbols)
                
                # Update cache
                with cache_lock:
                    for pred in predictions:
                        symbol = pred.get('symbol')
                        if symbol:
                            prediction_cache[symbol] = {
                                'prediction': pred,
                                'timestamp': datetime.now().isoformat()
                            }
                
                # Log results
                successful = len([p for p in predictions if 'error' not in p])
                failed = len(predictions) - successful
                
                duration = time.time() - iteration_start
                
                logger.info(f"Iteration complete: {successful} successful, {failed} failed, {duration:.2f}s")
                
                # Log predictions to file
                log_file = Path("logs") / f"continuous_predictions_{datetime.now().strftime('%Y%m%d')}.jsonl"
                with open(log_file, 'a') as f:
                    for pred in predictions:
                        f.write(json.dumps(pred) + '\n')
                
                # Display summary
                print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Iteration #{self.iteration_count}: {successful}/{len(predictions)} successful")
                
                if successful == 0 and failed > 0:
                    print(f"\n  [WARNING] No models trained yet!")
                    print(f"  [ACTION REQUIRED] Run: python run_interactive.py")
                    print(f"                    Choose option 1: Train models")
                    print(f"                    Train symbols: {', '.join(self.symbols)}")
                
                for pred in predictions:
                    if 'error' not in pred:
                        print(f"  {pred['symbol']}: {pred['action']} @ ${pred['current_price']:.2f} → ${pred['predicted_price']:.2f} (conf: {pred['confidence']:.2%})")
                    else:
                        print(f"  {pred['symbol']}: ERROR - {pred.get('error', 'Unknown')}")
                
                # Wait for next iteration
                logger.info(f"Next iteration in {self.interval_minutes} minutes...")
                time.sleep(self.interval_minutes * 60)
                
            except Exception as e:
                logger.error(f"Error in continuous loop: {e}", exc_info=True)
                time.sleep(60)  # Wait 1 minute before retrying


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Start the API server"""
    # Print startup banner
    print("\n" + "="*80)
    print(" " * 20 + "STOCK PREDICTION MCP API SERVER")
    print("="*80)
    print(f"Host: {config_api.API_HOST}:{config_api.API_PORT}")
    print(f"Debug: {config_api.API_DEBUG}")
    print(f"CORS: {config_api.ENABLE_CORS}")
    print(f"Rate Limit: {config_api.RATE_LIMIT_PER_MINUTE}/min, {config_api.RATE_LIMIT_PER_HOUR}/hour")
    print("="*80 + "\n")
    
    # Start continuous prediction engine
    engine = ContinuousPredictionEngine(
        symbols=config_api.DEFAULT_SYMBOLS,
        interval_minutes=config_api.PREDICTION_INTERVAL_MINUTES
    )
    engine.start()
    
    print(f"Continuous prediction engine running: {config_api.PREDICTION_INTERVAL_MINUTES} min intervals")
    print(f"Tracking symbols: {', '.join(config_api.DEFAULT_SYMBOLS)}\n")
    
    try:
        # Start Flask app
        app.run(
            host=config_api.API_HOST,
            port=config_api.API_PORT,
            debug=config_api.API_DEBUG
        )
    finally:
        engine.stop()


if __name__ == "__main__":
    print("\n" + "="*80)
    print("Starting Stock Prediction MCP API Server")
    print("="*80)
    print("\nIMPORTANT:")
    print("1. Make sure you've trained models first (run run_interactive.py)")
    print("2. Edit config_api.py and change JWT_SECRET_KEY for production")
    print("3. The continuous prediction engine will start automatically")
    print("\nPress Ctrl+C to stop the server\n")
    print("="*80 + "\n")
    
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nServer stopped by user. Goodbye!")
    except Exception as e:
        print(f"\n\nError starting server: {e}")
        import sys
        sys.exit(1)

