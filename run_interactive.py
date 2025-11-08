"""
Interactive Stock Prediction System
Asks user for stock symbols and runs training/predictions
"""

import sys
from typing import List
import pandas as pd

from core.data_ingest import DataIngester
from core.features import FeatureEngineer
from core.models.baseline_lightgbm import BaselineLightGBM
from core.models.baseline_xgboost import BaselineXGBoost
from core.models.dqn_agent import DQNTradingAgent
from core.config import LOG_DIR
from core.utils import setup_logger
import json
from datetime import datetime

logger = setup_logger(__name__, "interactive.log")


def print_banner():
    """Print welcome banner"""
    print("\n" + "="*80)
    print(" " * 20 + "STOCK PREDICTION AGENT - INTERACTIVE MODE")
    print("="*80)
    print("\nWelcome! This system will help you train models and get predictions.")
    print("\nSupported formats:")
    print("  - Indian NSE stocks: RPOWER.NS, TCS.NS, RELIANCE.NS")
    print("  - Indian BSE stocks: RPOWER.BO, TCS.BO, RELIANCE.BO")
    print("  - US stocks: AAPL, MSFT, TSLA")
    print("  - Any stock Yahoo Finance supports")
    print("="*80 + "\n")


def get_user_symbols() -> List[str]:
    """
    Ask user for stock symbols
    
    Returns:
        List of stock symbols
    """
    print("Enter stock symbols (separate multiple symbols with spaces)")
    print("Examples:")
    print("  - Single: RPOWER.NS")
    print("  - Multiple: RPOWER.NS TCS.NS INFY.NS")
    print("  - Mixed: RPOWER.NS AAPL TSLA")
    print()
    
    while True:
        user_input = input("Stock symbols: ").strip()
        
        if not user_input:
            print("Error: Please enter at least one symbol\n")
            continue
        
        symbols = user_input.split()
        
        # Validate format
        print(f"\nYou entered {len(symbols)} symbol(s):")
        for i, sym in enumerate(symbols, 1):
            print(f"  {i}. {sym}")
        
        confirm = input("\nIs this correct? (y/n): ").strip().lower()
        
        if confirm == 'y':
            return symbols
        else:
            print("\nLet's try again...\n")


def get_user_choice() -> str:
    """
    Ask user what they want to do
    
    Returns:
        User's choice
    """
    print("\nWhat would you like to do?")
    print("  1. Train models (required first time)")
    print("  2. Get predictions (batch - one time)")
    print("  3. Run continuous predictions (auto-updates every 5 min)")
    print("  4. Both - Train then predict")
    print("  5. Exit")
    print()
    
    while True:
        choice = input("Enter choice (1-5): ").strip()
        
        if choice in ['1', '2', '3', '4', '5']:
            return choice
        else:
            print("Invalid choice. Please enter 1, 2, 3, 4, or 5\n")


def train_models(symbols: List[str]):
    """Train models for given symbols"""
    print("\n" + "="*80)
    print("TRAINING MODELS")
    print("="*80)
    print(f"Symbols: {', '.join(symbols)}")
    print("This may take 10-30 seconds per symbol...")
    print()
    
    from core.config import get_symbol_cache_path
    import json
    
    ingester = DataIngester()
    engineer = FeatureEngineer()
    
    results = {}
    
    for i, symbol in enumerate(symbols, 1):
        print(f"\n[{i}/{len(symbols)}] Processing {symbol}...")
        
        try:
            # Fetch ALL data (10 categories) - use 2 years for optimal performance
            print(f"  - Fetching 2 years of historical data + fundamentals...")
            all_data = ingester.fetch_all_data(
                symbol,
                period="2y",  # 2 years is optimal (enough history, not too much)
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
                print(f"  - ERROR: Insufficient data for {symbol}")
                results[symbol] = "FAILED - Insufficient data"
                continue
            
            # Check data freshness (handle timezone-aware dates)
            latest_date = df.index[-1]
            # Remove timezone if present
            if hasattr(latest_date, 'tz') and latest_date.tz is not None:
                latest_date_naive = latest_date.tz_localize(None)
            else:
                latest_date_naive = latest_date
            
            days_old = (pd.Timestamp.now() - latest_date_naive).days
            
            print(f"  - Downloaded {len(df)} rows")
            print(f"  - Date range: {df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')}")
            print(f"  - Latest data is {days_old} days old")
            
            if days_old > 7:
                print(f"  - WARNING: Data is {days_old} days old (stale data!)")
            else:
                print(f"  - Data freshness: OK")
            
            # Save to cache in JSON format ONLY
            print(f"  - Saving data to cache...")
            
            # Save as JSON (readable format - ONLY format we use)
            json_path = ingester.cache_dir / f"{symbol}_all_data.json"
            
            # Filter out bid/ask fields from company_info
            company_info = all_data.get('info', {}).copy()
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
            
            print(f"  - Data saved: .json (readable format)")
            
            # Calculate features
            print(f"  - Calculating 79 technical indicators...")
            features_df = engineer.calculate_all_features(df, symbol)
            
            if features_df.empty or len(features_df) < 50:
                print(f"  - ERROR: Feature calculation failed or insufficient rows after cleaning")
                print(f"  - Features shape: {features_df.shape}")
                results[symbol] = "FAILED - Feature calculation"
                continue
            
            print(f"  - Calculated {features_df.shape[1]} features on {len(features_df)} rows")
            engineer.save_features(features_df, symbol)
            
            # Prepare data for all models
            exclude_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'Dividends', 'Stock Splits']
            feature_cols = [col for col in features_df.columns if col not in exclude_cols]
            
            print(f"\n  -> Training 3 models for {symbol}...")
            print(f"  -> Using {len(feature_cols)} features")
            
            # Model 1: LightGBM
            print(f"\n  [1/3] Training LightGBM model...")
            lgbm = BaselineLightGBM(model_version=f"{symbol}_v1")
            X, y = lgbm.prepare_data(features_df, target_horizon=1, target_type="return")
            lgbm.train(X, y, use_time_series_cv=False)
            lgbm.save(f"lightgbm_{symbol}")
            print(f"  -> LightGBM model saved")
            
            # Model 2: XGBoost
            print(f"\n  [2/3] Training XGBoost model...")
            xgb_model = BaselineXGBoost(model_version=f"{symbol}_v1")
            X_xgb, y_xgb = xgb_model.prepare_data(features_df, target_horizon=1, target_type="return")
            xgb_model.train(X_xgb, y_xgb, use_time_series_cv=False)
            xgb_model.save(f"xgboost_{symbol}")
            print(f"  -> XGBoost model saved")
            
            # Model 3: DQN Agent (Extensive Deep RL)
            print(f"\n  [3/3] Training DQN (Deep Q-Network) agent...")
            print(f"  -> This may take 1-2 minutes (training neural network)...")
            
            returns = features_df['Close'].pct_change().shift(-1).iloc[:-1].dropna()
            features_df_aligned = features_df.iloc[:-1]
            
            dqn_agent = DQNTradingAgent(n_features=len(feature_cols))
            dqn_metrics = dqn_agent.train(features_df_aligned, returns, verbose=True)
            dqn_agent.save(f"dqn_{symbol}")
            
            print(f"\n  -> DQN agent trained successfully!")
            print(f"  -> DQN Cumulative Reward: {dqn_metrics['cumulative_reward']:.4f}")
            print(f"  -> DQN Sharpe Ratio: {dqn_metrics['sharpe_ratio']:.4f}")
            print(f"  -> DQN Win Rate: {dqn_metrics['win_rate']:.2%}")
            print(f"  -> DQN agent saved with checkpoint")
            
            print(f"\n  [SUCCESS] All 3 models trained for {symbol}!")
            print(f"  -> LightGBM + XGBoost (Price Prediction)")
            print(f"  -> DQN (Action Selection with Deep RL)")
            results[symbol] = "SUCCESS"
            
        except Exception as e:
            print(f"  - ERROR: {e}")
            results[symbol] = f"FAILED - {str(e)[:50]}"
    
    # Summary
    print("\n" + "="*80)
    print("TRAINING SUMMARY")
    print("="*80)
    for symbol, status in results.items():
        print(f"  {symbol}: {status}")
    print("="*80 + "\n")
    
    # Save manifest of successfully trained symbols
    successful_symbols = [s for s, status in results.items() if status == "SUCCESS"]
    if successful_symbols:
        manifest_file = LOG_DIR / "trained_symbols.json"
        manifest_data = {
            "symbols": successful_symbols,
            "trained_at": datetime.now().isoformat(),
            "count": len(successful_symbols)
        }
        with open(manifest_file, 'w') as f:
            json.dump(manifest_data, f, indent=2)
        print(f"[OK] Training manifest saved: {', '.join(successful_symbols)}\n")


class LivePredictionSystem:
    """
    Real-time prediction system - integrated into run_interactive.py
    """
    
    def __init__(self, symbols: List[str]):
        """Initialize prediction system"""
        self.symbols = symbols
        self.ingester = DataIngester()
        self.engineer = FeatureEngineer()
        
        # Load trained models (3 models per symbol)
        self.lgbm_models = {}
        self.xgb_models = {}
        self.dqn_agents = {}
        self.feature_columns = {}
        
        logger.info(f"LivePredictionSystem initialized for {len(symbols)} symbols")
        self._load_models()
    
    def _load_models(self):
        """Load all trained models"""
        logger.info("Loading trained models...")
        
        for symbol in self.symbols:
            try:
                # Model 1: LightGBM
                lgbm = BaselineLightGBM()
                lgbm.load(f"lightgbm_{symbol}")
                self.lgbm_models[symbol] = lgbm
                
                # Model 2: XGBoost
                xgb_model = BaselineXGBoost()
                xgb_model.load(f"xgboost_{symbol}")
                self.xgb_models[symbol] = xgb_model
                
                # Model 3: DQN
                n_features = len(lgbm.feature_columns)
                dqn = DQNTradingAgent(n_features=n_features)
                dqn.load(f"dqn_{symbol}")
                self.dqn_agents[symbol] = dqn
                
                self.feature_columns[symbol] = lgbm.feature_columns
                logger.info(f"[OK] Loaded 3 models for {symbol}")
                
            except Exception as e:
                logger.error(f"[ERROR] Error loading models for {symbol}: {e}")
    
    def generate_prediction(self, symbol: str) -> dict:
        """Generate ensemble prediction for a symbol"""
        try:
            # Fetch data
            df = self.ingester.fetch_live_data(symbol, period="1y")
            
            if df.empty:
                return self._error_prediction(symbol, "No data available")
            
            # Calculate features
            features_df = self.engineer.calculate_all_features(df, symbol)
            
            if features_df.empty:
                return self._error_prediction(symbol, "Feature calculation failed")
            
            # Get current price and latest features
            current_price = features_df['Close'].iloc[-1]
            feature_cols = self.feature_columns[symbol]
            latest_features = features_df[feature_cols].iloc[-1:]
            latest_features_array = latest_features.values.flatten()
            
            # Get predictions from all 3 models
            lgbm_model = self.lgbm_models[symbol]
            lgbm_return = lgbm_model.predict(latest_features)[0]
            lgbm_price = current_price * (1 + lgbm_return)
            
            xgb_model = self.xgb_models[symbol]
            xgb_return = xgb_model.predict(latest_features)[0]
            xgb_price = current_price * (1 + xgb_return)
            
            dqn_agent = self.dqn_agents[symbol]
            dqn_action, dqn_q_value, dqn_conf = dqn_agent.predict(latest_features_array)
            
            # Ensemble price (average of LightGBM + XGBoost)
            ensemble_price = (lgbm_price * 0.5) + (xgb_price * 0.5)
            ensemble_return = (ensemble_price - current_price) / current_price
            
            # === IMPROVED ENSEMBLE LOGIC ===
            # Rule: If both price models agree strongly, trust them over DQN
            # Only let DQN override when price predictions are weak/conflicting
            
            action_votes = {'LONG': 1, 'SHORT': -1, 'HOLD': 0}
            
            # Check if price models agree
            lgbm_direction = 1 if lgbm_return > 0.003 else (-1 if lgbm_return < -0.003 else 0)
            xgb_direction = 1 if xgb_return > 0.003 else (-1 if xgb_return < -0.003 else 0)
            price_agreement = (lgbm_direction == xgb_direction) and (lgbm_direction != 0)
            
            if price_agreement:
                # Both price models agree strongly - give them 60% weight
                # Since they agree: lgbm_direction == xgb_direction
                # We use their consensus direction (both point same way)
                consensus_direction = lgbm_direction  # Same as xgb_direction
                price_vote = consensus_direction * 0.6
                dqn_vote = action_votes.get(dqn_action, 0) * dqn_conf * 0.4
                decision_maker = "Price Models (Strong Agreement)"
            else:
                # Price models disagree or weak - let DQN decide (70% weight)
                dqn_vote = action_votes.get(dqn_action, 0) * dqn_conf * 0.7
                price_direction = 1 if ensemble_return > 0.005 else (-1 if ensemble_return < -0.005 else 0)
                price_vote = price_direction * 0.3
                decision_maker = "DQN (Price Models Uncertain)"
            
            total_vote = dqn_vote + price_vote
            
            # Determine final action
            if total_vote > 0.15:
                final_action = "LONG"
            elif total_vote < -0.15:
                final_action = "SHORT"
            else:
                final_action = "HOLD"
            
            # Confidence calculation
            dqn_action_vote = action_votes.get(dqn_action, 0)
            price_dir = 1 if ensemble_return > 0 else (-1 if ensemble_return < 0 else 0)
            
            # Agreement: Do DQN and price predictions align?
            if dqn_action_vote * price_dir > 0:
                agreement = 1.0  # Agree
                ensemble_confidence = min(0.95, dqn_conf + 0.2)  # Boost confidence
            elif dqn_action_vote * price_dir < 0:
                agreement = 0.3  # Disagree
                ensemble_confidence = dqn_conf * 0.6  # Reduce confidence
            else:
                agreement = 0.5  # Neutral
                ensemble_confidence = dqn_conf
            
            ensemble_score = ensemble_confidence * abs(total_vote)
            
            # Build prediction
            prediction = {
                "symbol": symbol,
                "timestamp": datetime.now().isoformat(),
                "current_price": round(float(current_price), 2),
                "predicted_price": round(float(ensemble_price), 2),
                "predicted_return": round(float(ensemble_return) * 100, 2),
                "action": final_action,
                "score": round(float(ensemble_score), 4),
                "confidence": round(float(ensemble_confidence), 4),
                "reason": f"LGBM:{lgbm_return*100:+.2f}% | XGB:{xgb_return*100:+.2f}% | DQN:{dqn_action} | {decision_maker}",
                "model_version": "ensemble-v2(lgbm+xgb+dqn)",
                "ensemble_details": {
                    "decision_maker": decision_maker,
                    "price_agreement": price_agreement,
                    "models_align": agreement >= 0.8,
                    "total_vote": round(float(total_vote), 4)
                },
                "individual_predictions": {
                    "lightgbm": {"return": round(float(lgbm_return) * 100, 2), "price": round(float(lgbm_price), 2)},
                    "xgboost": {"return": round(float(xgb_return) * 100, 2), "price": round(float(xgb_price), 2)},
                    "dqn": {"action": dqn_action, "q_value": round(float(dqn_q_value), 4), "confidence": round(float(dqn_conf), 4)}
                }
            }
            
            # Add warning if models disagree
            if agreement < 0.8:
                prediction["warning"] = "Models disagree - reduced confidence"
            
            return prediction
            
        except Exception as e:
            logger.error(f"Error predicting {symbol}: {e}")
            return self._error_prediction(symbol, str(e))
    
    def _error_prediction(self, symbol: str, error_msg: str) -> dict:
        """Generate error prediction"""
        return {
            "symbol": symbol,
            "timestamp": datetime.now().isoformat(),
            "error": error_msg,
            "action": "HOLD",
            "score": 0.0,
            "confidence": 0.0
        }
    
    def run_batch_predictions(self) -> List[dict]:
        """Run predictions for all symbols"""
        predictions = []
        
        for symbol in self.symbols:
            if symbol not in self.lgbm_models:
                logger.warning(f"Skipping {symbol} (model not loaded)")
                continue
            
            pred = self.generate_prediction(symbol)
            predictions.append(pred)
            
            # Save to individual log file
            log_file = LOG_DIR / f"predictions_{symbol}_{datetime.now().strftime('%Y%m%d')}.jsonl"
            with open(log_file, 'a') as f:
                f.write(json.dumps(pred) + '\n')
        
        # Save batch predictions
        batch_file = LOG_DIR / f"batch_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(batch_file, 'w') as f:
            json.dump(predictions, f, indent=2)
        
        logger.info(f"Batch predictions saved to {batch_file}")
        return predictions
    
    def display_summary(self, predictions: List[dict]):
        """Display prediction summary"""
        print(f"\n{'='*100}")
        print(f"{'PREDICTIONS SUMMARY':^100}")
        print(f"{'='*100}")
        print(f"{'Symbol':<12} {'Current':<10} {'Predicted':<10} {'Change':<8} {'Action':<8} {'Conf':<8} {'Reason':<40}")
        print(f"{'-'*100}")
        
        for pred in predictions:
            if 'error' in pred:
                print(f"{pred['symbol']:<12} {'ERROR':^10} {pred['error']:<60}")
                continue
            
            symbol = pred['symbol']
            current = pred['current_price']
            predicted = pred['predicted_price']
            change = pred['predicted_return']
            action = pred['action']
            conf = pred['confidence']
            reason = pred.get('reason', 'N/A')[:38]
            
            change_str = f"+{change:.2f}%" if change > 0 else f"{change:.2f}%"
            
            print(
                f"{symbol:<12} ${current:<9.2f} ${predicted:<9.2f} {change_str:<8} "
                f"{action:<8} {conf:<8.3f} {reason:<40}"
            )
        
        print(f"{'='*100}\n")


def run_predictions(symbols: List[str], continuous: bool = False):
    """Run predictions for given symbols"""
    print("\n" + "="*80)
    if continuous:
        print("CONTINUOUS PREDICTIONS (Every 5 minutes)")
        print("Press Ctrl+C to stop")
    else:
        print("BATCH PREDICTIONS (One-time)")
    print("="*80)
    print(f"Symbols: {', '.join(symbols)}\n")
    
    try:
        system = LivePredictionSystem(symbols=symbols)
        
        if continuous:
            logger.info("Starting continuous prediction loop...")
            # Simple continuous loop
            while True:
                predictions = system.run_batch_predictions()
                system.display_summary(predictions)
                
                print(f"\n[WAIT] Waiting 5 minutes until next update...")
                import time
                time.sleep(5 * 60)
        else:
            predictions = system.run_batch_predictions()
            system.display_summary(predictions)
            
            # Show JSON output
            print("\nPredictions saved to:")
            for pred in predictions:
                if 'symbol' in pred:
                    print(f"  - logs/predictions_{pred['symbol']}_{datetime.now().strftime('%Y%m%d')}.jsonl")
            print(f"  - logs/batch_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    
    except KeyboardInterrupt:
        print("\n\nStopped by user.")
    except Exception as e:
        print(f"\nError: {e}")
        logger.error(f"Prediction error: {e}", exc_info=True)


def main():
    """Main interactive loop"""
    print_banner()
    
    while True:
        # Get user's choice
        choice = get_user_choice()
        
        if choice == '5':
            print("\nGoodbye! Thanks for using the Stock Prediction Agent.\n")
            sys.exit(0)
        
        # Get stock symbols
        symbols = get_user_symbols()
        
        # Execute based on choice
        if choice == '1':
            # Train only
            train_models(symbols)
            
        elif choice == '2':
            # Predict only (batch)
            run_predictions(symbols, continuous=False)
            
        elif choice == '3':
            # Predict continuous
            run_predictions(symbols, continuous=True)
            
        elif choice == '4':
            # Train then predict
            train_models(symbols)
            
            print("\nTraining complete! Now generating predictions...\n")
            input("Press Enter to continue...")
            
            run_predictions(symbols, continuous=False)
        
        # Ask if user wants to continue
        print("\n" + "="*80)
        continue_choice = input("Do you want to analyze more stocks? (y/n): ").strip().lower()
        
        if continue_choice != 'y':
            print("\nGoodbye! Thanks for using the Stock Prediction Agent.\n")
            break
        
        print("\n")


if __name__ == "__main__":
    main()

