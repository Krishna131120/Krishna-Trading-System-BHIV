# Stock Prediction API Configuration
# NOTE: This is a default config. For production, use environment variables!

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file if it exists
env_path = Path(__file__).parent / '.env'
if env_path.exists():
    load_dotenv(env_path)
    print(f"✅ Loaded configuration from .env file")
else:
    print(f"⚠️  No .env file found. Using defaults. Run 'python generate_jwt_secret.py' to create one.")

# API Configuration
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", 5000))
API_DEBUG = os.getenv("API_DEBUG", "False").lower() == "true"

# JWT Authentication
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "dev-secret-key-CHANGE-IN-PRODUCTION")
JWT_ALGORITHM = "HS256"
JWT_EXPIRATION_HOURS = 24

# Rate Limiting
RATE_LIMIT_PER_MINUTE = 60
RATE_LIMIT_PER_HOUR = 1000

# Prediction Engine
PREDICTION_INTERVAL_MINUTES = int(os.getenv("PREDICTION_INTERVAL_MINUTES", 5))

# Get symbols from training manifest (most recently trained)
def get_trained_symbols_from_manifest():
    """Get symbols from training manifest (shows only recently trained)"""
    import json
    
    manifest_path = Path(__file__).parent / "logs" / "trained_symbols.json"
    
    if manifest_path.exists():
        try:
            with open(manifest_path, 'r') as f:
                manifest = json.load(f)
            
            symbols = manifest.get('symbols', [])
            trained_at = manifest.get('trained_at', 'Unknown')
            
            print(f"\n[Loading from training manifest...]")
            print(f"  Training session: {trained_at}")
            for symbol in symbols:
                print(f"  ✓ {symbol}")
            
            return symbols
        except Exception as e:
            print(f"⚠️  Error reading manifest: {e}")
            return None
    
    return None

# Fallback: Scan all models in folder (if no manifest)
def scan_all_models():
    """Scan all models in folder (fallback if no manifest)"""
    models_dir = Path(__file__).parent / "models"
    if not models_dir.exists():
        return []
    
    lightgbm_files = list(models_dir.glob("lightgbm_*.pkl"))
    
    symbols = []
    for file in lightgbm_files:
        filename = file.stem
        if filename.endswith("_scaler"):
            continue
        
        symbol = filename.replace("lightgbm_", "")
        
        xgb_exists = (models_dir / f"xgboost_{symbol}.pkl").exists() or \
                     (models_dir / f"xgboost_{symbol}.json").exists()
        dqn_exists = (models_dir / f"dqn_{symbol}.pkl").exists()
        
        if xgb_exists and dqn_exists:
            symbols.append(symbol)
    
    return symbols

# Priority: Manifest > .env override > Scan all > Fallback
print("\n" + "="*60)
print("Detecting trained symbols...")
print("="*60)

# Try manifest first (shows only recently trained)
detected_symbols = get_trained_symbols_from_manifest()

if detected_symbols:
    DEFAULT_SYMBOLS = detected_symbols
    print(f"\n✅ Using {len(DEFAULT_SYMBOLS)} recently trained symbols")
    print(f"   Symbols: {', '.join(DEFAULT_SYMBOLS)}")
else:
    # Check .env override
    env_symbols = os.getenv("DEFAULT_SYMBOLS", "")
    if env_symbols:
        DEFAULT_SYMBOLS = [s.strip() for s in env_symbols.split(",")]
        print(f"\n⚠️  Using .env override: {', '.join(DEFAULT_SYMBOLS)}")
    else:
        # Fallback: Scan all models
        print(f"\n[No manifest found, scanning models folder...]")
        DEFAULT_SYMBOLS = scan_all_models()
        
        if DEFAULT_SYMBOLS:
            print(f"✅ Found {len(DEFAULT_SYMBOLS)} trained symbols: {', '.join(DEFAULT_SYMBOLS)}")
        else:
            DEFAULT_SYMBOLS = []
            print(f"\n⚠️  No trained models found!")
            print(f"⚠️  Run: python run_interactive.py → Option 1 → Train models")

print("="*60 + "\n")

BATCH_SIZE = 10

# Auto-Training Configuration
ENABLE_AUTO_TRAINING = True  # Auto-train models on first request
MODEL_EXPIRATION_DAYS = 30  # Delete models older than this
PARALLEL_TRAINING = True  # Train multiple symbols in parallel
MAX_PARALLEL_WORKERS = 3  # Max concurrent training jobs

# GPU Configuration
USE_GPU = True  # Use GPU for DQN training if available
FORCE_CPU = False  # Set to True to force CPU even if GPU available

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_TO_FILE = True
LOG_ROTATION_SIZE_MB = 10

# Security
ALLOWED_ORIGINS = ["http://localhost:3000", "http://localhost:5000", "http://127.0.0.1:5000"]
ENABLE_CORS = True

# Model Configuration
MIN_CONFIDENCE_THRESHOLD = 0.3
USE_TIME_SERIES_CV = False
CACHE_ENABLED = True

# Human-in-the-Loop Feedback System
ENABLE_FEEDBACK_LEARNING = True  # Enable user feedback learning
FEEDBACK_FINE_TUNE_EPOCHS = 10  # Number of epochs for fine-tuning
FEEDBACK_LEARNING_RATE = 0.0001  # Lower LR for stable fine-tuning
FEEDBACK_BATCH_SIZE = 32  # Batch size for feedback training
MAX_FEEDBACK_MEMORY = 1000  # Max feedback entries per symbol
FEEDBACK_RATE_LIMIT_PER_MINUTE = 10  # Max feedback submissions per minute

