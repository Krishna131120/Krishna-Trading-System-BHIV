"""
MCP (Model Context Protocol) Adapter
Wraps the prediction system for API/tool integration
Includes auto-training, model expiration, and parallel processing
"""

import json
import time
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

from core.data_ingest import DataIngester
from core.features import FeatureEngineer
from core.models.baseline_lightgbm import BaselineLightGBM
from core.models.baseline_xgboost import BaselineXGBoost
from core.models.dqn_agent import DQNTradingAgent
from core.config import LOG_DIR, MODEL_DIR
from core.utils import setup_logger
import config_api

logger = setup_logger(__name__, "mcp_adapter.log")


class MCPPredictionAdapter:
    """
    MCP-style adapter for stock prediction system
    Handles request/response formatting and logging
    """
    
    def __init__(self):
        """Initialize the MCP adapter"""
        self.ingester = DataIngester()
        self.engineer = FeatureEngineer()
        self.loaded_models = {}  # {symbol: {lgbm, xgb, dqn, features, trained_at}}
        self.request_log_file = LOG_DIR / "mcp_requests.jsonl"
        self.training_lock = {}  # Track which symbols are currently training
        
        logger.info("MCP Prediction Adapter initialized")
        logger.info(f"Auto-training: {'Enabled' if config_api.ENABLE_AUTO_TRAINING else 'Disabled'}")
        logger.info(f"Model expiration: {config_api.MODEL_EXPIRATION_DAYS} days")
        logger.info(f"GPU support: {'Enabled' if config_api.USE_GPU else 'Disabled'}")
        logger.info(f"Parallel training: {'Enabled' if config_api.PARALLEL_TRAINING else 'Disabled'}")
    
    def log_request(self, endpoint: str, request_data: Dict, response_data: Dict, duration_ms: float):
        """Log all requests and responses"""
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "endpoint": endpoint,
            "request": request_data,
            "response": response_data,
            "duration_ms": round(duration_ms, 2),
            "success": "error" not in response_data
        }
        
        with open(self.request_log_file, 'a') as f:
            f.write(json.dumps(log_entry) + '\n')
    
    def check_model_freshness(self, symbol: str, horizon: str = "intraday") -> Tuple[bool, Optional[datetime]]:
        """
        Check if model exists and is fresh (not expired)
        
        Args:
            symbol: Stock ticker
            horizon: Prediction horizon
            
        Returns:
            (is_fresh: bool, trained_at: datetime)
        """
        model_path = MODEL_DIR / f"lightgbm_{symbol}_{horizon}.pkl"
        
        if not model_path.exists():
            return False, None
        
        # Check file modification time
        model_time = datetime.fromtimestamp(model_path.stat().st_mtime)
        age_days = (datetime.now() - model_time).days
        
        is_fresh = age_days <= config_api.MODEL_EXPIRATION_DAYS
        
        if not is_fresh:
            logger.info(f"Model for {symbol} ({horizon}) is {age_days} days old (expired)")
        
        return is_fresh, model_time
    
    def delete_expired_models(self, symbol: str):
        """Delete all model files for a symbol (all horizons)"""
        logger.info(f"Deleting expired models for {symbol}...")
        
        horizons = ["intraday", "short", "long"]
        
        model_files = []
        for h in horizons:
            model_files.extend([
                f"lightgbm_{symbol}_{h}.pkl",
                f"lightgbm_{symbol}_{h}_scaler.pkl",
                f"xgboost_{symbol}_{h}.pkl",
                f"xgboost_{symbol}_{h}.json",
                f"xgboost_{symbol}_{h}_scaler.pkl",
                f"xgboost_{symbol}_{h}_metadata.pkl",
            ])
        
        # DQN is shared across horizons
        model_files.extend([
            f"dqn_{symbol}.pkl",
            f"dqn_{symbol}_metrics.pkl"
        ])
        
        for filename in model_files:
            file_path = MODEL_DIR / filename
            if file_path.exists():
                file_path.unlink()
                logger.debug(f"Deleted: {filename}")
        
        # Remove from loaded models (all horizon keys)
        for h in horizons:
            model_key = f"{symbol}_{h}"
            if model_key in self.loaded_models:
                del self.loaded_models[model_key]
        
        logger.info(f"Expired models deleted for {symbol} (all horizons)")
    
    def auto_train_symbol(self, symbol: str, verbose: bool = True) -> bool:
        """
        Automatically train all 3 models for a symbol
        
        Args:
            symbol: Stock ticker
            verbose: Show detailed training progress
            
        Returns:
            True if successful, False otherwise
        """
        if verbose:
            print(f"\n{'='*80}")
            print(f"AUTO-TRAINING: {symbol}")
            print(f"{'='*80}")
        
        logger.info(f"Starting auto-training for {symbol}")
        training_start = time.time()
        
        try:
            # Step 1: Fetch ALL historical data (with fundamentals)
            if verbose:
                print(f"\n[1/5] Fetching 2 years of historical data + fundamentals for {symbol}...")
            
            logger.info(f"Fetching complete data for {symbol}...")
            
            # Fetch complete data (same as run_interactive.py)
            all_data = self.ingester.fetch_all_data(
                symbol,
                period="2y",
                include_fundamentals=True,
                include_analyst=True,
                include_ownership=True,
                include_earnings=True,
                include_options=False,
                include_news=True
            )
            
            # Extract OHLCV DataFrame
            df = all_data.get('price_history', pd.DataFrame())
            
            if df.empty or len(df) < 200:
                error_msg = f"Insufficient data for {symbol} (got {len(df)} rows, need 200+)"
                logger.error(error_msg)
                if verbose:
                    print(f"  [ERROR] {error_msg}")
                return False
            
            if verbose:
                print(f"  ✓ Downloaded {len(df)} days of price data")
                print(f"  ✓ Date range: {df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')}")
                print(f"  ✓ Company info: {'Yes' if all_data.get('info') else 'No'}")
                print(f"  ✓ Analyst data: {'Yes' if all_data.get('recommendations') is not None else 'No'}")
            
            logger.info(f"Data fetched: {len(df)} rows with fundamentals")
            
            # Save to cache in JSON format (same as run_interactive.py)
            if verbose:
                print(f"  → Saving data to cache...")
            
            json_path = self.ingester.cache_dir / f"{symbol}_all_data.json"
            
            # Filter out bid/ask fields
            company_info = all_data.get('info', {}).copy() if all_data.get('info') else {}
            fields_to_remove = ['bid', 'ask', 'bidSize', 'askSize']
            for field in fields_to_remove:
                company_info.pop(field, None)
            
            json_data = {
                'metadata': all_data.get('metadata', {}),
                'price_history': df.to_dict('records') if not df.empty else [],
                'price_summary': {
                    'rows': len(df),
                    'start_date': str(df.index[0]) if not df.empty else None,
                    'end_date': str(df.index[-1]) if not df.empty else None,
                    'latest_close': float(df['Close'].iloc[-1]) if not df.empty else None
                },
                'company_info': company_info,
                'analyst_recommendations': all_data.get('recommendations').to_dict('records') if all_data.get('recommendations') is not None and not all_data.get('recommendations').empty else [],
                'financials_available': not all_data.get('financials', pd.DataFrame()).empty,
                'balance_sheet_available': not all_data.get('balance_sheet', pd.DataFrame()).empty,
                'cashflow_available': not all_data.get('cashflow', pd.DataFrame()).empty,
                'earnings': all_data.get('earnings').to_dict() if all_data.get('earnings') is not None and not all_data.get('earnings').empty else {},
                'news': all_data.get('news', [])
            }
            
            with open(json_path, 'w') as f:
                json.dump(json_data, f, indent=2, default=str)
            
            if verbose:
                print(f"  ✓ Data saved to: {json_path}")
            
            logger.info(f"Data cached to {json_path}")
            
            # Step 2: Calculate features
            if verbose:
                print(f"\n[2/5] Calculating 79 technical indicators...")
            
            logger.info(f"Calculating features for {symbol}...")
            features_df = self.engineer.calculate_all_features(df, symbol)
            
            if features_df.empty or len(features_df) < 50:
                error_msg = f"Feature calculation failed for {symbol}"
                logger.error(error_msg)
                if verbose:
                    print(f"  [ERROR] {error_msg}")
                return False
            
            if verbose:
                print(f"  ✓ Calculated {features_df.shape[1]} features on {len(features_df)} rows")
            
            logger.info(f"Features calculated: {features_df.shape}")
            
            # Save features to JSON (same as run_interactive.py)
            if verbose:
                print(f"  → Saving features to logs...")
            
            self.engineer.save_features(features_df, symbol)
            
            if verbose:
                print(f"  ✓ Features saved to: data/features/{symbol}_features.json")
            
            logger.info(f"Features saved for {symbol}")
            
            # Prepare feature columns
            exclude_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'Dividends', 'Stock Splits']
            feature_cols = [col for col in features_df.columns if col not in exclude_cols]
            
            if verbose:
                print(f"  → Using {len(feature_cols)} features for training")
            
            # Step 3: Train LightGBM for ALL horizons
            if verbose:
                print(f"\n[3/5] Training LightGBM models for all horizons...")
            
            logger.info(f"Training LightGBM for {symbol} (all horizons)...")
            
            # Train for intraday (1 day)
            lgbm_intraday = BaselineLightGBM(model_version=f"{symbol}_intraday_v1")
            X_intra, y_intra = lgbm_intraday.prepare_data(features_df, target_horizon=1, target_type="return")
            lgbm_metrics_intra = lgbm_intraday.train(X_intra, y_intra, use_time_series_cv=False)
            lgbm_intraday.save(f"lightgbm_{symbol}_intraday")
            
            # Train for short-term (5 days)
            lgbm_short = BaselineLightGBM(model_version=f"{symbol}_short_v1")
            X_short, y_short = lgbm_short.prepare_data(features_df, target_horizon=5, target_type="return")
            lgbm_metrics_short = lgbm_short.train(X_short, y_short, use_time_series_cv=False)
            lgbm_short.save(f"lightgbm_{symbol}_short")
            
            # Train for long-term (30 days)
            lgbm_long = BaselineLightGBM(model_version=f"{symbol}_long_v1")
            X_long, y_long = lgbm_long.prepare_data(features_df, target_horizon=30, target_type="return")
            lgbm_metrics_long = lgbm_long.train(X_long, y_long, use_time_series_cv=False)
            lgbm_long.save(f"lightgbm_{symbol}_long")
            
            if verbose:
                print(f"  ✓ LightGBM trained for 3 horizons:")
                print(f"    - Intraday (1d):  RMSE={lgbm_metrics_intra.get('test', {}).get('RMSE', 'N/A')}")
                print(f"    - Short-term (5d): RMSE={lgbm_metrics_short.get('test', {}).get('RMSE', 'N/A')}")
                print(f"    - Long-term (30d): RMSE={lgbm_metrics_long.get('test', {}).get('RMSE', 'N/A')}")
                print(f"  → Models saved to:")
                print(f"    - models/lightgbm_{symbol}_intraday.pkl")
                print(f"    - models/lightgbm_{symbol}_short.pkl")
                print(f"    - models/lightgbm_{symbol}_long.pkl")
            
            logger.info(f"LightGBM trained for {symbol} (all horizons)")
            
            # Step 4: Train XGBoost for ALL horizons
            if verbose:
                print(f"\n[4/5] Training XGBoost models for all horizons...")
            
            logger.info(f"Training XGBoost for {symbol} (all horizons)...")
            
            # Train for intraday (1 day)
            xgb_intraday = BaselineXGBoost(model_version=f"{symbol}_intraday_v1")
            X_xgb_intra, y_xgb_intra = xgb_intraday.prepare_data(features_df, target_horizon=1, target_type="return")
            xgb_metrics_intra = xgb_intraday.train(X_xgb_intra, y_xgb_intra, use_time_series_cv=False)
            xgb_intraday.save(f"xgboost_{symbol}_intraday")
            
            # Train for short-term (5 days)
            xgb_short = BaselineXGBoost(model_version=f"{symbol}_short_v1")
            X_xgb_short, y_xgb_short = xgb_short.prepare_data(features_df, target_horizon=5, target_type="return")
            xgb_metrics_short = xgb_short.train(X_xgb_short, y_xgb_short, use_time_series_cv=False)
            xgb_short.save(f"xgboost_{symbol}_short")
            
            # Train for long-term (30 days)
            xgb_long = BaselineXGBoost(model_version=f"{symbol}_long_v1")
            X_xgb_long, y_xgb_long = xgb_long.prepare_data(features_df, target_horizon=30, target_type="return")
            xgb_metrics_long = xgb_long.train(X_xgb_long, y_xgb_long, use_time_series_cv=False)
            xgb_long.save(f"xgboost_{symbol}_long")
            
            if verbose:
                print(f"  ✓ XGBoost trained for 3 horizons:")
                print(f"    - Intraday (1d):  RMSE={xgb_metrics_intra.get('test', {}).get('RMSE', 'N/A')}")
                print(f"    - Short-term (5d): RMSE={xgb_metrics_short.get('test', {}).get('RMSE', 'N/A')}")
                print(f"    - Long-term (30d): RMSE={xgb_metrics_long.get('test', {}).get('RMSE', 'N/A')}")
                print(f"  → Models saved to:")
                print(f"    - models/xgboost_{symbol}_intraday.json")
                print(f"    - models/xgboost_{symbol}_short.json")
                print(f"    - models/xgboost_{symbol}_long.json")
            
            logger.info(f"XGBoost trained for {symbol} (all horizons)")
            
            # Step 5: Train DQN Agent
            if verbose:
                print(f"\n[5/5] Training DQN (Deep Q-Network) agent...")
                print(f"  → This may take 1-2 minutes (training neural network on {'GPU' if config_api.USE_GPU else 'CPU'})...")
            
            logger.info(f"Training DQN for {symbol}...")
            returns = features_df['Close'].pct_change().shift(-1).iloc[:-1].dropna()
            features_df_aligned = features_df.iloc[:-1]
            
            dqn_agent = DQNTradingAgent(n_features=len(feature_cols))
            dqn_metrics = dqn_agent.train(features_df_aligned, returns, verbose=verbose)
            dqn_agent.save(f"dqn_{symbol}")
            
            if verbose:
                print(f"\n  ✓ DQN agent trained!")
                print(f"    - Cumulative Reward: {dqn_metrics['cumulative_reward']:.4f}")
                print(f"    - Sharpe Ratio: {dqn_metrics['sharpe_ratio']:.4f}")
                print(f"    - Win Rate: {dqn_metrics['win_rate']:.2%}")
            
            logger.info(f"DQN trained for {symbol}")
            
            # Verify models were saved
            if verbose:
                print(f"\n  → Verifying saved models...")
            
            saved_models = []
            for h in ["intraday", "short", "long"]:
                lgbm_path = MODEL_DIR / f"lightgbm_{symbol}_{h}.pkl"
                xgb_path_json = MODEL_DIR / f"xgboost_{symbol}_{h}.json"
                xgb_path_pkl = MODEL_DIR / f"xgboost_{symbol}_{h}.pkl"
                dqn_path = MODEL_DIR / f"dqn_{symbol}.pkl"
                
                if lgbm_path.exists() and (xgb_path_json.exists() or xgb_path_pkl.exists()) and dqn_path.exists():
                    saved_models.append(h)
                    if verbose:
                        print(f"    ✓ {h} models saved successfully")
                else:
                    if verbose:
                        print(f"    ✗ {h} models NOT saved (missing files!)")
                    logger.error(f"Models not saved for {symbol}_{h}: lgbm={lgbm_path.exists()}, xgb={xgb_path_json.exists() or xgb_path_pkl.exists()}, dqn={dqn_path.exists()}")
            
            if not saved_models:
                error_msg = f"No models were saved for {symbol}!"
                logger.error(error_msg)
                if verbose:
                    print(f"\n  [ERROR] {error_msg}")
                return False
            
            # Small delay to ensure all files are fully written
            time.sleep(0.5)
            
            # Load the newly trained models for all horizons
            if verbose:
                print(f"\n  → Loading trained models into memory...")
            
            loaded_count = 0
            for h in saved_models:
                if self.load_models_for_symbol(symbol, h, force_reload=True):
                    loaded_count += 1
                    if verbose:
                        print(f"    ✓ Loaded {h} models")
                else:
                    logger.error(f"Failed to load {h} models after training for {symbol}")
                    if verbose:
                        print(f"    ✗ Failed to load {h} models")
            
            if loaded_count == 0:
                logger.error(f"No models could be loaded after training for {symbol}")
                return False
            
            training_duration = time.time() - training_start
            
            if verbose:
                print(f"\n{'='*80}")
                print(f"✅ AUTO-TRAINING COMPLETE: {symbol}")
                print(f"   Duration: {training_duration:.1f} seconds ({training_duration/60:.1f} minutes)")
                print(f"   Models trained:")
                print(f"     - LightGBM × 3 (intraday, short-term, long-term)")
                print(f"     - XGBoost × 3 (intraday, short-term, long-term)")
                print(f"     - DQN × 1 (shared across horizons)")
                print(f"   Total: 7 models saved")
                print(f"{'='*80}\n")
            
            logger.info(f"Auto-training complete for {symbol} in {training_duration:.1f}s (7 models)")
            
            return True
            
        except Exception as e:
            error_msg = f"Auto-training failed for {symbol}: {e}"
            logger.error(error_msg, exc_info=True)
            if verbose:
                print(f"\n[ERROR] {error_msg}\n")
            return False
    
    def load_models_for_symbol(self, symbol: str, horizon: str = "intraday", force_reload: bool = False) -> bool:
        """
        Load trained models for a symbol and specific horizon
        
        Args:
            symbol: Stock ticker
            horizon: Prediction horizon (intraday/short/long)
            force_reload: Force reload even if already in memory
            
        Returns:
            True if successful, False otherwise
        """
        model_key = f"{symbol}_{horizon}"
        
        if model_key in self.loaded_models and not force_reload:
            return True  # Already loaded
        
        try:
            # Map horizon to model suffix
            horizon_map = {
                "intraday": "intraday",
                "short": "short",
                "long": "long"
            }
            suffix = horizon_map.get(horizon, "intraday")
            
            # Check model existence and freshness
            model_path = MODEL_DIR / f"lightgbm_{symbol}_{suffix}.pkl"
            
            if not model_path.exists():
                logger.debug(f"Model file not found: {model_path}")
                return False
            
            # Get trained time
            trained_at = datetime.fromtimestamp(model_path.stat().st_mtime)
            
            # Check freshness (skip if force_reload during initial load after training)
            if not force_reload:
                age_days = (datetime.now() - trained_at).days
                
                if age_days > config_api.MODEL_EXPIRATION_DAYS:
                    logger.info(f"Model for {symbol} ({horizon}) expired, deleting...")
                    self.delete_expired_models(symbol)
                    return False
            
            # Load LightGBM for this horizon
            try:
                lgbm = BaselineLightGBM()
                lgbm.load(f"lightgbm_{symbol}_{suffix}")
                logger.debug(f"LightGBM loaded for {symbol}_{suffix}")
            except Exception as e:
                logger.error(f"Failed to load LightGBM for {symbol}_{suffix}: {e}")
                # Check if file exists
                model_path = MODEL_DIR / f"lightgbm_{symbol}_{suffix}.pkl"
                logger.error(f"  Model path: {model_path}, exists: {model_path.exists()}")
                return False
            
            # Load XGBoost for this horizon
            try:
                xgb_model = BaselineXGBoost()
                xgb_model.load(f"xgboost_{symbol}_{suffix}")
                logger.debug(f"XGBoost loaded for {symbol}_{suffix}")
            except Exception as e:
                logger.error(f"Failed to load XGBoost for {symbol}_{suffix}: {e}")
                return False
            
            # Load DQN (shared across horizons)
            try:
                n_features = len(lgbm.feature_columns)
                dqn = DQNTradingAgent(n_features=n_features)
                dqn.load(f"dqn_{symbol}")
                logger.debug(f"DQN loaded for {symbol}")
            except Exception as e:
                logger.error(f"Failed to load DQN for {symbol}: {e}")
                return False
            
            self.loaded_models[model_key] = {
                'lgbm': lgbm,
                'xgb': xgb_model,
                'dqn': dqn,
                'feature_columns': lgbm.feature_columns,
                'trained_at': trained_at,
                'horizon': horizon
            }
            
            logger.info(f"Loaded models for {symbol} ({horizon}, trained: {trained_at})")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load models for {symbol} ({horizon}): {e}", exc_info=True)
            return False
    
    def predict_symbol(self, symbol: str, horizon: str = "intraday", risk_profile: str = "moderate") -> Dict:
        """
        Generate prediction for a single symbol
        With auto-training if model doesn't exist
        
        Args:
            symbol: Stock ticker
            horizon: Prediction horizon (intraday, short, medium, long)
            risk_profile: Risk tolerance (conservative, moderate, aggressive)
            
        Returns:
            Prediction dictionary
        """
        auto_trained = False
        training_duration = 0
        
        try:
            # Normalize horizon
            horizon_normalized = horizon.lower()
            if horizon_normalized not in ["intraday", "short", "long"]:
                return {"symbol": symbol, "error": f"Invalid horizon: {horizon}. Use: intraday, short, or long"}
            
            # Check if models exist and are fresh for this horizon
            if not self.load_models_for_symbol(symbol, horizon_normalized):
                # Models don't exist or expired
                if config_api.ENABLE_AUTO_TRAINING:
                    logger.info(f"Models not found for {symbol} ({horizon_normalized}), auto-training...")
                    print(f"\n[AUTO-TRAIN] {symbol} ({horizon_normalized}) - Model not found, training automatically...")
                    
                    training_start = time.time()
                    success = self.auto_train_symbol(symbol, verbose=True)
                    training_duration = time.time() - training_start
                    
                    if not success:
                        return {"symbol": symbol, "error": "Auto-training failed"}
                    
                    auto_trained = True
                    logger.info(f"Auto-training successful for {symbol}")
                    
                    # Models already loaded by auto_train_symbol, just verify
                    model_key = f"{symbol}_{horizon_normalized}"
                    if model_key not in self.loaded_models:
                        logger.error(f"Models not found in memory after auto-training for {symbol} ({horizon_normalized})")
                        return {"symbol": symbol, "error": f"Auto-training completed but models not loaded for horizon: {horizon_normalized}"}
                else:
                    return {"symbol": symbol, "error": f"Models not trained for this symbol ({horizon_normalized}, auto-training disabled)"}
            
            # Fetch latest data
            df = self.ingester.fetch_live_data(symbol, period="1y")
            if df.empty:
                return {"symbol": symbol, "error": "No data available"}
            
            # Calculate features
            features_df = self.engineer.calculate_all_features(df, symbol)
            if features_df.empty:
                return {"symbol": symbol, "error": "Feature calculation failed"}
            
            # Get current price
            current_price = features_df['Close'].iloc[-1]
            
            # Get latest features (use correct model key with horizon)
            model_key = f"{symbol}_{horizon_normalized}"
            models = self.loaded_models[model_key]
            feature_cols = models['feature_columns']
            latest_features = features_df[feature_cols].iloc[-1:]
            latest_features_array = latest_features.values.flatten()
            
            # Get horizon-specific target days
            horizon_days = {"intraday": 1, "short": 5, "long": 30}
            target_days = horizon_days.get(horizon_normalized, 1)
            
            # Get predictions from all 3 models (horizon-specific!)
            lgbm_return = models['lgbm'].predict(latest_features)[0]
            lgbm_price = current_price * (1 + lgbm_return)
            
            xgb_return = models['xgb'].predict(latest_features)[0]
            xgb_price = current_price * (1 + xgb_return)
            
            dqn_action, dqn_q_value, dqn_conf = models['dqn'].predict(latest_features_array)
            
            # Ensemble logic (same as run_interactive.py)
            ensemble_price = (lgbm_price * 0.5) + (xgb_price * 0.5)
            ensemble_return = (ensemble_price - current_price) / current_price
            
            # Intelligent voting
            action_votes = {'LONG': 1, 'SHORT': -1, 'HOLD': 0}
            
            lgbm_direction = 1 if lgbm_return > 0.003 else (-1 if lgbm_return < -0.003 else 0)
            xgb_direction = 1 if xgb_return > 0.003 else (-1 if xgb_return < -0.003 else 0)
            price_agreement = (lgbm_direction == xgb_direction) and (lgbm_direction != 0)
            
            if price_agreement:
                consensus_direction = lgbm_direction
                price_vote = consensus_direction * 0.6
                dqn_vote = action_votes.get(dqn_action, 0) * dqn_conf * 0.4
                decision_maker = "Price Models (Strong Agreement)"
            else:
                dqn_vote = action_votes.get(dqn_action, 0) * dqn_conf * 0.7
                price_direction = 1 if ensemble_return > 0.005 else (-1 if ensemble_return < -0.005 else 0)
                price_vote = price_direction * 0.3
                decision_maker = "DQN (Price Models Uncertain)"
            
            total_vote = dqn_vote + price_vote
            
            final_action = "LONG" if total_vote > 0.15 else ("SHORT" if total_vote < -0.15 else "HOLD")
            
            # Confidence calculation
            dqn_action_vote = action_votes.get(dqn_action, 0)
            price_dir = 1 if ensemble_return > 0 else (-1 if ensemble_return < 0 else 0)
            
            if dqn_action_vote * price_dir > 0:
                agreement = 1.0
                ensemble_confidence = min(0.95, dqn_conf + 0.2)
            elif dqn_action_vote * price_dir < 0:
                agreement = 0.3
                ensemble_confidence = dqn_conf * 0.6
            else:
                agreement = 0.5
                ensemble_confidence = dqn_conf
            
            ensemble_score = ensemble_confidence * abs(total_vote)
            
            # Apply risk profile adjustment
            if risk_profile == "conservative":
                ensemble_confidence *= 0.8
                if final_action != "HOLD" and ensemble_confidence < 0.5:
                    final_action = "HOLD"
            elif risk_profile == "aggressive":
                ensemble_confidence *= 1.1
                if total_vote > 0.05:
                    final_action = "LONG"
                elif total_vote < -0.05:
                    final_action = "SHORT"
            
            # Build prediction with horizon details
            horizon_info = {
                "intraday": {"days": 1, "description": "Same day / Next day"},
                "short": {"days": 5, "description": "3-5 days (Swing trading)"},
                "long": {"days": 30, "description": "1 month (Position trading)"}
            }
            
            prediction = {
                "symbol": symbol,
                "timestamp": datetime.now().isoformat(),
                "current_price": round(float(current_price), 2),
                "predicted_price": round(float(ensemble_price), 2),
                "predicted_return": round(float(ensemble_return) * 100, 2),
                "horizon": horizon_normalized,
                "horizon_details": {
                    "type": horizon_normalized,
                    "target_days": target_days,
                    "description": horizon_info[horizon_normalized]["description"]
                },
                "action": final_action,
                "score": round(float(ensemble_score), 4),
                "confidence": round(float(ensemble_confidence), 4),
                "risk_profile": risk_profile,
                "reason": f"LGBM:{lgbm_return*100:+.2f}% | XGB:{xgb_return*100:+.2f}% | DQN:{dqn_action} | {decision_maker}",
                "model_version": f"ensemble-v2(lgbm+xgb+dqn)-{horizon_normalized}",
                "ensemble_details": {
                    "decision_maker": decision_maker,
                    "price_agreement": price_agreement,
                    "models_align": agreement >= 0.8,
                    "total_vote": round(float(total_vote), 4)
                },
                "individual_predictions": {
                    "lightgbm": {"return": round(float(lgbm_return) * 100, 2), "price": round(float(lgbm_price), 2), "horizon": horizon_normalized},
                    "xgboost": {"return": round(float(xgb_return) * 100, 2), "price": round(float(xgb_price), 2), "horizon": horizon_normalized},
                    "dqn": {"action": dqn_action, "q_value": round(float(dqn_q_value), 4), "confidence": round(float(dqn_conf), 4)}
                }
            }
            
            # Add auto-training metadata if applicable
            if auto_trained:
                prediction["auto_trained"] = True
                prediction["training_duration_seconds"] = round(training_duration, 1)
                prediction["model_trained_at"] = datetime.now().isoformat()
                print(f"[INFO] {symbol} was auto-trained in {training_duration:.1f}s")
            
            # Add warnings
            if agreement < 0.8:
                prediction["warning"] = "Models disagree - reduced confidence"
            
            # Save prediction to individual log file (same as run_interactive.py)
            log_file = LOG_DIR / f"predictions_{symbol}_{datetime.now().strftime('%Y%m%d')}.jsonl"
            with open(log_file, 'a') as f:
                f.write(json.dumps(prediction) + '\n')
            
            logger.info(f"Prediction saved to {log_file}")
            
            return prediction
            
        except Exception as e:
            logger.error(f"Error predicting {symbol}: {e}", exc_info=True)
            return {"symbol": symbol, "error": str(e)}
    
    def predict_batch(self, symbols: List[str], horizon: str = "intraday", risk_profile: str = "moderate") -> List[Dict]:
        """
        Generate predictions for multiple symbols
        With parallel training for untrained symbols
        
        Args:
            symbols: List of stock tickers
            horizon: Prediction horizon
            risk_profile: Risk tolerance
            
        Returns:
            List of prediction dictionaries
        """
        # Check which symbols need training (for requested horizon)
        symbols_need_training = []
        symbols_ready = []
        
        for symbol in symbols:
            if self.load_models_for_symbol(symbol, horizon):
                symbols_ready.append(symbol)
            else:
                symbols_need_training.append(symbol)
        
        # Auto-train needed symbols (in parallel if enabled)
        if symbols_need_training and config_api.ENABLE_AUTO_TRAINING:
            if config_api.PARALLEL_TRAINING and len(symbols_need_training) > 1:
                # Parallel training
                print(f"\n[AUTO-TRAIN] Training {len(symbols_need_training)} symbols in parallel...")
                print(f"  Symbols: {', '.join(symbols_need_training)}")
                print(f"  Max workers: {config_api.MAX_PARALLEL_WORKERS}\n")
                
                with ThreadPoolExecutor(max_workers=config_api.MAX_PARALLEL_WORKERS) as executor:
                    # Submit training jobs
                    future_to_symbol = {
                        executor.submit(self.auto_train_symbol, symbol, verbose=True): symbol 
                        for symbol in symbols_need_training
                    }
                    
                    # Wait for completion
                    for future in as_completed(future_to_symbol):
                        symbol = future_to_symbol[future]
                        try:
                            success = future.result()
                            if success:
                                symbols_ready.append(symbol)
                            logger.info(f"Parallel training completed for {symbol}: {'Success' if success else 'Failed'}")
                        except Exception as e:
                            logger.error(f"Parallel training error for {symbol}: {e}")
            else:
                # Sequential training
                for symbol in symbols_need_training:
                    if self.auto_train_symbol(symbol, verbose=True):
                        symbols_ready.append(symbol)
        
        # Generate predictions for all ready symbols
        predictions = []
        for symbol in symbols:
            pred = self.predict_symbol(symbol, horizon, risk_profile)
            predictions.append(pred)
        
        # Save batch predictions (same as run_interactive.py)
        if predictions:
            batch_file = LOG_DIR / f"batch_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(batch_file, 'w') as f:
                json.dump(predictions, f, indent=2)
            logger.info(f"Batch predictions saved to {batch_file}")
        
        return predictions
    
    def scan_all(self, symbols: Optional[List[str]] = None, min_confidence: float = 0.5) -> Dict:
        """
        Scan multiple symbols and return ranked shortlist
        
        Args:
            symbols: List of symbols to scan (if None, uses default)
            min_confidence: Minimum confidence threshold
            
        Returns:
            Dictionary with ranked predictions
        """
        from config_api import DEFAULT_SYMBOLS
        
        if symbols is None:
            symbols = DEFAULT_SYMBOLS
        
        # Get predictions for all symbols
        predictions = self.predict_batch(symbols)
        
        # Filter by confidence
        filtered = [p for p in predictions if p.get('confidence', 0) >= min_confidence and 'error' not in p]
        
        # Rank by score (descending)
        ranked = sorted(filtered, key=lambda x: x.get('score', 0), reverse=True)
        
        # Separate by action
        long_candidates = [p for p in ranked if p.get('action') == 'LONG']
        short_candidates = [p for p in ranked if p.get('action') == 'SHORT']
        
        return {
            "timestamp": datetime.now().isoformat(),
            "total_scanned": len(symbols),
            "total_qualified": len(filtered),
            "min_confidence": min_confidence,
            "top_long": long_candidates[:10],
            "top_short": short_candidates[:10],
            "all_predictions": ranked
        }
    
    def analyze_custom(self, symbol: str) -> Dict:
        """
        Deep analysis of a custom ticker
        
        Args:
            symbol: Stock ticker
            
        Returns:
            Detailed analysis dictionary
        """
        # Get basic prediction
        prediction = self.predict_symbol(symbol)
        
        if "error" in prediction:
            return prediction
        
        # Add additional analysis
        try:
            # Fetch fresh data
            df = self.ingester.fetch_live_data(symbol, period="1y")
            features_df = self.engineer.calculate_all_features(df, symbol)
            
            # Get recent price action
            recent_prices = df['Close'].tail(30).tolist()
            
            # Calculate additional metrics
            volatility = df['Close'].pct_change().std() * (252 ** 0.5)  # Annualized
            
            # Get top features from LightGBM
            models = self.loaded_models.get(symbol, {})
            if 'lgbm' in models:
                top_features = models['lgbm'].get_top_features(10)
                feature_importance = top_features.to_dict('records')
            else:
                feature_importance = []
            
            prediction["deep_analysis"] = {
                "recent_prices": [round(float(p), 2) for p in recent_prices],
                "annualized_volatility": round(float(volatility), 4),
                "feature_importance": feature_importance,
                "data_points": len(df),
                "latest_date": str(df.index[-1])
            }
            
            return prediction
            
        except Exception as e:
            logger.error(f"Error in deep analysis for {symbol}: {e}")
            prediction["deep_analysis"] = {"error": str(e)}
            return prediction
    
    def process_feedback(
        self,
        symbol: str,
        predicted_action: str,
        user_feedback: str,
        prediction_timestamp: Optional[str] = None
    ) -> Dict:
        """
        Process user feedback for a prediction and fine-tune the DQN agent
        
        Args:
            symbol: Stock ticker
            predicted_action: Action that was predicted (LONG/SHORT/HOLD)
            user_feedback: User's feedback (correct/incorrect/partially_correct)
            prediction_timestamp: When the prediction was made (optional)
            
        Returns:
            Dictionary with feedback processing results
        """
        try:
            # Validate feedback type
            valid_feedbacks = ['correct', 'incorrect', 'partially_correct']
            if user_feedback.lower() not in valid_feedbacks:
                return {
                    'status': 'error',
                    'message': f"Invalid feedback type. Must be one of: {', '.join(valid_feedbacks)}"
                }
            
            # Validate action
            valid_actions = ['LONG', 'SHORT', 'HOLD']
            if predicted_action.upper() not in valid_actions:
                return {
                    'status': 'error',
                    'message': f"Invalid action. Must be one of: {', '.join(valid_actions)}"
                }
            
            # Check if feedback learning is enabled
            if not config_api.ENABLE_FEEDBACK_LEARNING:
                return {
                    'status': 'disabled',
                    'message': 'Feedback learning is disabled in configuration'
                }
            
            logger.info(f"Processing feedback for {symbol}: action={predicted_action}, feedback={user_feedback}")
            
            # Load latest prediction for this symbol to get the state (features)
            prediction_log = LOG_DIR / f"predictions_{symbol}_{datetime.now().strftime('%Y%m%d')}.jsonl"
            
            latest_prediction = None
            if prediction_log.exists():
                with open(prediction_log, 'r') as f:
                    lines = f.readlines()
                    if lines:
                        # Get the most recent prediction
                        latest_prediction = json.loads(lines[-1])
            
            if not latest_prediction:
                logger.warning(f"No recent prediction found for {symbol}")
                return {
                    'status': 'error',
                    'message': f'No recent prediction found for {symbol}. Make a prediction first.'
                }
            
            # Get the features (state) from the latest data
            features_file = Path("data/features") / f"{symbol}_features.json"
            if not features_file.exists():
                return {
                    'status': 'error',
                    'message': f'No features found for {symbol}'
                }
            
            with open(features_file, 'r') as f:
                features_data = json.load(f)
            
            # Extract feature values as numpy array
            import numpy as np
            feature_values = features_data.get('current_features', {})
            
            # Get feature columns in the correct order
            model_key = f"{symbol}_intraday"  # Use intraday model as default
            if model_key not in self.loaded_models:
                # Try to load the model
                if not self.load_models_for_symbol(symbol, "intraday"):
                    return {
                        'status': 'error',
                        'message': f'Models not found for {symbol}. Train models first.'
                    }
            
            feature_columns = self.loaded_models[model_key]['feature_columns']
            
            # Create state array with features in correct order
            state = np.array([feature_values.get(col, 0.0) for col in feature_columns])
            
            # Get the DQN agent
            dqn_agent = self.loaded_models[model_key]['dqn']
            
            # Add feedback to DQN agent
            reward = dqn_agent.add_feedback(
                state=state,
                action=predicted_action.upper(),
                feedback_type=user_feedback.lower()
            )
            
            # Fine-tune the DQN agent
            fine_tune_results = dqn_agent.fine_tune_from_feedback(
                num_epochs=config_api.FEEDBACK_FINE_TUNE_EPOCHS,
                learning_rate=config_api.FEEDBACK_LEARNING_RATE,
                batch_size=config_api.FEEDBACK_BATCH_SIZE
            )
            
            # Save the updated DQN model
            dqn_agent.save(f"dqn_{symbol}")
            
            # Save feedback memory to persistent storage
            feedback_memory_file = Path("data") / "feedback_memory.json"
            dqn_agent.save_feedback_memory(symbol, feedback_memory_file)
            
            # Log feedback event
            feedback_log_file = LOG_DIR / "feedback_loop.json"
            feedback_event = {
                'timestamp': datetime.now().isoformat(),
                'symbol': symbol,
                'predicted_action': predicted_action.upper(),
                'user_feedback': user_feedback.lower(),
                'reward_adjustment': reward,
                'fine_tune_status': fine_tune_results.get('status'),
                'fine_tune_loss': fine_tune_results.get('avg_loss'),
                'fine_tune_epochs': fine_tune_results.get('num_epochs'),
                'model_updated': True,
                'prediction_timestamp': prediction_timestamp or latest_prediction.get('timestamp')
            }
            
            # Append to feedback log
            if feedback_log_file.exists():
                with open(feedback_log_file, 'r') as f:
                    feedback_log = json.load(f)
            else:
                feedback_log = []
            
            feedback_log.append(feedback_event)
            
            # Keep only last 1000 entries
            if len(feedback_log) > config_api.MAX_FEEDBACK_MEMORY:
                feedback_log = feedback_log[-config_api.MAX_FEEDBACK_MEMORY:]
            
            with open(feedback_log_file, 'w') as f:
                json.dump(feedback_log, f, indent=2)
            
            logger.info(f"Feedback processed successfully for {symbol}")
            logger.info(f"  Reward: {reward:.2f}, Fine-tune loss: {fine_tune_results.get('avg_loss', 'N/A')}")
            
            return {
                'status': 'success',
                'message': 'DQN agent updated with your feedback',
                'symbol': symbol,
                'feedback_recorded': True,
                'reward_adjustment': round(reward, 2),
                'fine_tune_iterations': fine_tune_results.get('num_epochs', 0),
                'fine_tune_loss': round(fine_tune_results.get('avg_loss', 0), 6) if fine_tune_results.get('avg_loss') else None,
                'model_updated': True,
                'feedback_count': len(dqn_agent.replay_buffer)
            }
            
        except Exception as e:
            logger.error(f"Error processing feedback for {symbol}: {e}", exc_info=True)
            return {
                'status': 'error',
                'message': f'Error processing feedback: {str(e)}'
            }
    
    def get_health(self) -> Dict:
        """Get system health status"""
        import psutil
        from pathlib import Path
        
        # Get model count
        model_dir = Path("models")
        model_files = list(model_dir.glob("*.pkl")) if model_dir.exists() else []
        
        # Get cache status
        cache_dir = Path("data/cache")
        cache_files = list(cache_dir.glob("*.json")) if cache_dir.exists() else []
        
        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "models": {
                "loaded": len(self.loaded_models),
                "total_files": len(model_files)
            },
            "cache": {
                "cached_symbols": len(cache_files)
            },
            "system": {
                "cpu_percent": psutil.cpu_percent(interval=1),
                "memory_percent": psutil.virtual_memory().percent,
                "disk_percent": psutil.disk_usage('/').percent
            }
        }
