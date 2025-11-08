"""
Configuration loader and settings management
"""

import os
from pathlib import Path
from typing import List
from dotenv import load_dotenv

# Load environment variables from config.env if it exists
config_file = Path("config.env")
if config_file.exists():
    load_dotenv(config_file)

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Data directories
DATA_CACHE_DIR = PROJECT_ROOT / os.getenv("DATA_CACHE_DIR", "data/cache")
FEATURE_CACHE_DIR = PROJECT_ROOT / os.getenv("FEATURE_CACHE_DIR", "data/features")
MODEL_DIR = PROJECT_ROOT / os.getenv("MODEL_DIR", "models")
LOG_DIR = PROJECT_ROOT / os.getenv("LOG_DIR", "logs")

# Create directories if they don't exist
for directory in [DATA_CACHE_DIR, FEATURE_CACHE_DIR, MODEL_DIR, LOG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Market Data Settings
DEFAULT_SYMBOLS: List[str] = os.getenv("DEFAULT_SYMBOLS", "AAPL,MSFT,GOOGL,AMZN,TSLA").split(",")
HISTORICAL_PERIOD = os.getenv("HISTORICAL_PERIOD", "2y")
UPDATE_INTERVAL_MINUTES = int(os.getenv("UPDATE_INTERVAL_MINUTES", "5"))

# Model Training Settings
TRAIN_TEST_SPLIT = float(os.getenv("TRAIN_TEST_SPLIT", "0.8"))
VALIDATION_SPLIT = float(os.getenv("VALIDATION_SPLIT", "0.1"))
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
EARLY_STOPPING_ROUNDS = int(os.getenv("EARLY_STOPPING_ROUNDS", "50"))
MAX_BOOSTING_ROUNDS = int(os.getenv("MAX_BOOSTING_ROUNDS", "1000"))

# LightGBM Hyperparameters (optimized to prevent overfitting)
LGBM_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "boosting_type": "gbdt",
    "learning_rate": float(os.getenv("LGBM_LEARNING_RATE", "0.05")),
    "max_depth": int(os.getenv("LGBM_MAX_DEPTH", "6")),
    "num_leaves": int(os.getenv("LGBM_NUM_LEAVES", "31")),
    "min_data_in_leaf": int(os.getenv("LGBM_MIN_DATA_IN_LEAF", "20")),
    "feature_fraction": float(os.getenv("LGBM_FEATURE_FRACTION", "0.8")),
    "bagging_fraction": float(os.getenv("LGBM_BAGGING_FRACTION", "0.8")),
    "bagging_freq": int(os.getenv("LGBM_BAGGING_FREQ", "5")),
    "lambda_l1": float(os.getenv("LGBM_LAMBDA_L1", "0.1")),
    "lambda_l2": float(os.getenv("LGBM_LAMBDA_L2", "0.1")),
    "verbose": -1,
    "seed": RANDOM_SEED,
}

# RL Agent Settings
RL_EPSILON = float(os.getenv("RL_EPSILON", "0.1"))
RL_DECAY_RATE = float(os.getenv("RL_DECAY_RATE", "0.99"))
RL_MIN_SAMPLES = int(os.getenv("RL_MIN_SAMPLES", "100"))

# Prediction Settings
PREDICTION_HORIZON = os.getenv("PREDICTION_HORIZON", "intraday")
MIN_CONFIDENCE_THRESHOLD = float(os.getenv("MIN_CONFIDENCE_THRESHOLD", "0.6"))

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
ENABLE_DETAILED_LOGGING = os.getenv("ENABLE_DETAILED_LOGGING", "true").lower() == "true"


def get_symbol_cache_path(symbol: str) -> Path:
    """Get cache file path for a symbol"""
    return DATA_CACHE_DIR / f"{symbol}_data.parquet"


def get_feature_cache_path(symbol: str) -> Path:
    """Get feature cache file path for a symbol"""
    return FEATURE_CACHE_DIR / f"{symbol}_features.parquet"


def get_model_path(model_name: str) -> Path:
    """Get model file path"""
    return MODEL_DIR / f"{model_name}.pkl"


def get_log_path(log_name: str) -> Path:
    """Get log file path"""
    return LOG_DIR / log_name

