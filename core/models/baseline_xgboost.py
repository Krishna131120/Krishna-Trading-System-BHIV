"""
Baseline XGBoost Model for Price Prediction
Includes proper validation, early stopping, and cross-validation to prevent overfitting
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
import joblib
from typing import Tuple, Dict, Optional
from pathlib import Path

from core.config import (
    TRAIN_TEST_SPLIT,
    VALIDATION_SPLIT,
    RANDOM_SEED,
    EARLY_STOPPING_ROUNDS,
    MAX_BOOSTING_ROUNDS,
    get_model_path
)
from core.utils import setup_logger, calculate_metrics

logger = setup_logger(__name__, "baseline_xgboost.log")

# XGBoost hyperparameters optimized to prevent overfitting
XGBOOST_PARAMS = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'max_depth': 6,
    'learning_rate': 0.05,
    'min_child_weight': 20,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'gamma': 0.1,  # Regularization
    'reg_alpha': 0.1,  # L1 regularization
    'reg_lambda': 1.0,  # L2 regularization
    'random_state': RANDOM_SEED,
    'n_jobs': -1,
    'verbosity': 1
}


class BaselineXGBoost:
    """
    XGBoost model for predicting stock price movements
    Designed to work alongside LightGBM for ensemble predictions
    """
    
    def __init__(self, model_version: str = "v1"):
        """
        Initialize BaselineXGBoost
        
        Args:
            model_version: Version identifier for the model
        """
        self.model_version = model_version
        self.regressor = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.feature_importance = None
        
        logger.info(f"BaselineXGBoost initialized (version: {model_version})")
    
    def prepare_data(
        self,
        features_df: pd.DataFrame,
        target_horizon: int = 1,
        target_type: str = "return"
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features and target variables
        
        Args:
            features_df: DataFrame with all features
            target_horizon: Days ahead to predict (default 1 = next day)
            target_type: "return" for % change or "price" for absolute price
            
        Returns:
            Tuple of (X features, y target)
        """
        logger.info(f"Preparing data with target_horizon={target_horizon}, target_type={target_type}")
        
        # Exclude non-feature columns
        exclude_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'Dividends', 'Stock Splits']
        feature_cols = [col for col in features_df.columns if col not in exclude_cols]
        
        X = features_df[feature_cols].copy()
        
        # Create target variable
        if target_type == "return":
            # Predict price change percentage
            y = features_df['Close'].pct_change(periods=target_horizon).shift(-target_horizon)
        else:
            # Predict absolute price
            y = features_df['Close'].shift(-target_horizon)
        
        # Remove rows with NaN targets
        valid_idx = ~y.isna()
        X = X[valid_idx]
        y = y[valid_idx]
        
        # Store feature columns
        self.feature_columns = feature_cols
        
        logger.info(f"Data prepared: X shape={X.shape}, y shape={y.shape}")
        logger.info(f"Number of features: {len(feature_cols)}")
        
        return X, y
    
    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        use_time_series_cv: bool = False,
        n_splits: int = 5
    ) -> Dict:
        """
        Train XGBoost model with validation
        
        Args:
            X: Feature matrix
            y: Target variable
            use_time_series_cv: Use time series cross-validation
            n_splits: Number of CV splits
            
        Returns:
            Dictionary with training metrics
        """
        logger.info("Starting XGBoost model training...")
        logger.info(f"Training samples: {len(X)}, Features: {X.shape[1]}")
        
        # Replace infinite values with NaN, then fill with median
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())
        
        if use_time_series_cv:
            metrics = self._train_with_time_series_cv(X, y, n_splits)
        else:
            metrics = self._train_with_simple_split(X, y)
        
        return metrics
    
    def _train_with_simple_split(
        self,
        X: pd.DataFrame,
        y: pd.Series
    ) -> Dict:
        """
        Train with simple train/validation/test split (time-aware)
        
        Args:
            X: Feature matrix
            y: Target variable
            
        Returns:
            Training metrics
        """
        logger.info("Using simple time-aware train/val/test split")
        logger.info(f"  -> Splitting data with temporal order preserved (no shuffling)")
        
        # Time-aware split (no shuffling to preserve temporal order)
        train_size = int(len(X) * TRAIN_TEST_SPLIT)
        val_size = int(len(X) * VALIDATION_SPLIT)
        
        X_train = X.iloc[:train_size]
        y_train = y.iloc[:train_size]
        
        X_val = X.iloc[train_size:train_size + val_size]
        y_val = y.iloc[train_size:train_size + val_size]
        
        X_test = X.iloc[train_size + val_size:]
        y_test = y.iloc[train_size + val_size:]
        
        logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        logger.info(f"  -> Dataset split: Train={len(X_train)} ({TRAIN_TEST_SPLIT*100:.0f}%), Val={len(X_val)} ({VALIDATION_SPLIT*100:.0f}%), Test={len(X_test)} ({(1-TRAIN_TEST_SPLIT-VALIDATION_SPLIT)*100:.0f}%)")
        
        # Scale features
        logger.info(f"  -> Scaling features using StandardScaler...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)
        logger.info(f"  -> Feature scaling complete")
        
        # Create DMatrix (XGBoost's optimized data structure)
        dtrain = xgb.DMatrix(X_train_scaled, label=y_train)
        dval = xgb.DMatrix(X_val_scaled, label=y_val)
        dtest = xgb.DMatrix(X_test_scaled, label=y_test)
        
        # Train with early stopping
        eval_set = [(dtrain, 'train'), (dval, 'valid')]
        
        logger.info("Training XGBoost model...")
        self.regressor = xgb.train(
            XGBOOST_PARAMS,
            dtrain,
            num_boost_round=MAX_BOOSTING_ROUNDS,
            evals=eval_set,
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            verbose_eval=10  # Log every 10 iterations
        )
        
        # Get feature importance
        importance_dict = self.regressor.get_score(importance_type='gain')
        self.feature_importance = pd.DataFrame({
            'feature': list(importance_dict.keys()),
            'importance': list(importance_dict.values())
        }).sort_values('importance', ascending=False)
        
        logger.info(f"Best iteration: {self.regressor.best_iteration}")
        logger.info(f"Training stopped at iteration {self.regressor.best_iteration + 1}")
        
        # Evaluate on all sets
        logger.info(f"\n  -> Evaluating model performance on all datasets...")
        logger.info(f"  -> Predicting on training set ({len(X_train)} samples)...")
        y_train_pred = self.regressor.predict(dtrain)
        
        logger.info(f"  -> Predicting on validation set ({len(X_val)} samples)...")
        y_val_pred = self.regressor.predict(dval)
        
        logger.info(f"  -> Predicting on test set ({len(X_test)} samples)...")
        y_test_pred = self.regressor.predict(dtest)
        
        logger.info(f"  -> Calculating evaluation metrics...")
        train_metrics = calculate_metrics(y_train, y_train_pred)
        val_metrics = calculate_metrics(y_val, y_val_pred)
        test_metrics = calculate_metrics(y_test, y_test_pred)
        
        logger.info(f"\n  TRAIN METRICS: MAE={train_metrics['MAE']:.6f}, RMSE={train_metrics['RMSE']:.6f}, R2={train_metrics['R2']:.4f}")
        logger.info(f"  VAL   METRICS: MAE={val_metrics['MAE']:.6f}, RMSE={val_metrics['RMSE']:.6f}, R2={val_metrics['R2']:.4f}")
        logger.info(f"  TEST  METRICS: MAE={test_metrics['MAE']:.6f}, RMSE={test_metrics['RMSE']:.6f}, R2={test_metrics['R2']:.4f}")
        
        # Check for overfitting
        train_rmse = train_metrics['RMSE']
        val_rmse = val_metrics['RMSE']
        test_rmse = test_metrics['RMSE']
        
        if val_rmse > train_rmse * 1.5:
            logger.warning("[WARNING] Possible overfitting detected! Val RMSE >> Train RMSE")
        elif test_rmse > val_rmse * 1.3:
            logger.warning("[WARNING] Possible overfitting to validation set!")
        else:
            logger.info("[OK] XGBoost model generalization looks good!")
        
        return {
            'train': train_metrics,
            'validation': val_metrics,
            'test': test_metrics,
            'best_iteration': self.regressor.best_iteration,
            'feature_importance': self.feature_importance.head(20).to_dict() if self.feature_importance is not None else {}
        }
    
    def _train_with_time_series_cv(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_splits: int
    ) -> Dict:
        """
        Train with time series cross-validation for better generalization
        
        Args:
            X: Feature matrix
            y: Target variable
            n_splits: Number of CV splits
            
        Returns:
            CV metrics
        """
        logger.info(f"Using time series cross-validation with {n_splits} splits")
        
        tscv = TimeSeriesSplit(n_splits=n_splits)
        cv_scores = {
            'train_rmse': [],
            'val_rmse': [],
            'train_mae': [],
            'val_mae': []
        }
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X), 1):
            logger.info(f"\n=== Fold {fold}/{n_splits} ===")
            
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)
            
            # Create DMatrix
            dtrain = xgb.DMatrix(X_train_scaled, label=y_train)
            dval = xgb.DMatrix(X_val_scaled, label=y_val)
            
            # Train
            model = xgb.train(
                XGBOOST_PARAMS,
                dtrain,
                num_boost_round=MAX_BOOSTING_ROUNDS,
                evals=[(dtrain, 'train'), (dval, 'valid')],
                early_stopping_rounds=EARLY_STOPPING_ROUNDS,
                verbose_eval=False
            )
            
            # Evaluate
            y_train_pred = model.predict(dtrain)
            y_val_pred = model.predict(dval)
            
            train_metrics = calculate_metrics(y_train, y_train_pred)
            val_metrics = calculate_metrics(y_val, y_val_pred)
            
            cv_scores['train_rmse'].append(train_metrics['RMSE'])
            cv_scores['val_rmse'].append(val_metrics['RMSE'])
            cv_scores['train_mae'].append(train_metrics['MAE'])
            cv_scores['val_mae'].append(val_metrics['MAE'])
            
            logger.info(f"Fold {fold} - Train RMSE: {train_metrics['RMSE']:.4f}, Val RMSE: {val_metrics['RMSE']:.4f}")
        
        # Average CV scores
        avg_train_rmse = np.mean(cv_scores['train_rmse'])
        avg_val_rmse = np.mean(cv_scores['val_rmse'])
        std_val_rmse = np.std(cv_scores['val_rmse'])
        
        logger.info(f"\n=== Cross-Validation Results ===")
        logger.info(f"Average Train RMSE: {avg_train_rmse:.4f}")
        logger.info(f"Average Val RMSE: {avg_val_rmse:.4f} +/- {std_val_rmse:.4f}")
        
        # Check for overfitting
        if avg_val_rmse > avg_train_rmse * 1.5:
            logger.warning("[WARNING] Possible overfitting detected across CV folds!")
        else:
            logger.info("[OK] Cross-validation shows good generalization!")
        
        # Train final model on all data (except final test set)
        logger.info("\nTraining final XGBoost model on full training data...")
        test_size = int(len(X) * 0.1)
        X_train_full = X.iloc[:-test_size]
        y_train_full = y.iloc[:-test_size]
        X_test = X.iloc[-test_size:]
        y_test = y.iloc[-test_size:]
        
        # Scale
        X_train_scaled = self.scaler.fit_transform(X_train_full)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train final model
        dtrain = xgb.DMatrix(X_train_scaled, label=y_train_full)
        dtest = xgb.DMatrix(X_test_scaled, label=y_test)
        
        self.regressor = xgb.train(
            XGBOOST_PARAMS,
            dtrain,
            num_boost_round=int(np.mean([len(cv_scores['train_rmse'])])) * 100
        )
        
        # Feature importance
        importance_dict = self.regressor.get_score(importance_type='gain')
        self.feature_importance = pd.DataFrame({
            'feature': list(importance_dict.keys()),
            'importance': list(importance_dict.values())
        }).sort_values('importance', ascending=False)
        
        # Final test
        y_test_pred = self.regressor.predict(dtest)
        test_metrics = calculate_metrics(y_test, y_test_pred)
        
        logger.info(f"Final test metrics: {test_metrics}")
        
        return {
            'cv_scores': cv_scores,
            'avg_train_rmse': avg_train_rmse,
            'avg_val_rmse': avg_val_rmse,
            'std_val_rmse': std_val_rmse,
            'test': test_metrics,
            'feature_importance': self.feature_importance.head(20).to_dict() if self.feature_importance is not None else {}
        }
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X: Feature matrix
            
        Returns:
            Predictions array
        """
        if self.regressor is None:
            raise ValueError("Model not trained yet!")
        
        # Ensure features match training
        X = X[self.feature_columns]
        
        # Handle inf/nan
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())
        
        # Scale
        X_scaled = self.scaler.transform(X)
        
        # Convert to DMatrix
        dmatrix = xgb.DMatrix(X_scaled)
        
        # Predict
        predictions = self.regressor.predict(dmatrix)
        
        return predictions
    
    def predict_price(
        self,
        X: pd.DataFrame,
        current_price: float,
        target_type: str = "return"
    ) -> np.ndarray:
        """
        Predict future prices
        
        Args:
            X: Feature matrix
            current_price: Current stock price
            target_type: Type of prediction ("return" or "price")
            
        Returns:
            Predicted prices
        """
        predictions = self.predict(X)
        
        if target_type == "return":
            # Convert % return to price
            predicted_prices = current_price * (1 + predictions)
        else:
            predicted_prices = predictions
        
        return predicted_prices
    
    def save(self, model_name: Optional[str] = None):
        """
        Save model and scaler to disk
        
        Args:
            model_name: Custom model name (default: xgboost_{version})
        """
        if model_name is None:
            model_name = f"xgboost_{self.model_version}"
        
        # Use .json for XGBoost model (native format, no warnings)
        from core.config import MODEL_DIR
        model_path = MODEL_DIR / f"{model_name}.json"
        scaler_path = get_model_path(f"{model_name}_scaler")
        metadata_path = get_model_path(f"{model_name}_metadata")
        
        # Save model in JSON format (XGBoost's native format)
        self.regressor.save_model(str(model_path))
        
        # Save metadata separately
        metadata = {
            'feature_columns': self.feature_columns,
            'feature_importance': self.feature_importance,
            'model_version': self.model_version
        }
        joblib.dump(metadata, metadata_path)
        joblib.dump(self.scaler, scaler_path)
        
        logger.info(f"XGBoost model saved to {model_path}")
        logger.info(f"Scaler saved to {scaler_path}")
    
    def load(self, model_name: Optional[str] = None):
        """
        Load model and scaler from disk
        
        Args:
            model_name: Model name to load
        """
        if model_name is None:
            model_name = f"xgboost_{self.model_version}"
        
        from core.config import MODEL_DIR
        
        # Try .json first (new format), then .pkl (backward compatibility)
        json_path = MODEL_DIR / f"{model_name}.json"
        pkl_path = get_model_path(model_name)
        
        if json_path.exists():
            model_path = json_path
        elif pkl_path.exists():
            model_path = pkl_path
        else:
            raise FileNotFoundError(f"Model not found: {model_name}")
        
        scaler_path = get_model_path(f"{model_name}_scaler")
        metadata_path = get_model_path(f"{model_name}_metadata")
        
        # Load model (suppress warning for .pkl files)
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*Unknown file format.*")
            self.regressor = xgb.Booster()
            self.regressor.load_model(str(model_path))
        
        # Load metadata
        metadata = joblib.load(metadata_path)
        self.feature_columns = metadata['feature_columns']
        self.feature_importance = metadata['feature_importance']
        self.model_version = metadata.get('model_version', 'unknown')
        
        # Load scaler
        self.scaler = joblib.load(scaler_path)
        
        logger.info(f"XGBoost model loaded from {model_path}")
        logger.info(f"Model version: {self.model_version}")
        logger.info(f"Number of features: {len(self.feature_columns)}")
    
    def get_top_features(self, n: int = 20) -> pd.DataFrame:
        """
        Get top N most important features
        
        Args:
            n: Number of features to return
            
        Returns:
            DataFrame with top features
        """
        if self.feature_importance is None:
            raise ValueError("Model not trained yet!")
        
        return self.feature_importance.head(n)

