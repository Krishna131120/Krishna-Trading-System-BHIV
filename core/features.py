"""
Feature engineering module - Calculate 50+ technical indicators
Uses pandas-ta for robust indicator calculations
"""

import pandas as pd
import numpy as np
import pandas_ta as ta
from typing import Optional, List
from pathlib import Path

from core.config import FEATURE_CACHE_DIR, get_feature_cache_path
from core.utils import setup_logger, validate_dataframe

logger = setup_logger(__name__, "features.log")


class FeatureEngineer:
    """
    Calculate technical indicators and features for stock data
    """
    
    def __init__(self):
        """Initialize FeatureEngineer"""
        self.feature_cache_dir = FEATURE_CACHE_DIR
        self.feature_cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info("FeatureEngineer initialized")
    
    def calculate_all_features(self, df: pd.DataFrame, symbol: str = "UNKNOWN") -> pd.DataFrame:
        """
        Calculate all 50+ technical indicators
        
        Args:
            df: DataFrame with OHLCV data
            symbol: Stock symbol for logging
            
        Returns:
            DataFrame with all features added
        """
        if df.empty or len(df) < 200:
            logger.warning(f"Insufficient data for {symbol}: {len(df)} rows (need 200+)")
            return pd.DataFrame()
        
        logger.info(f"Calculating features for {symbol} with {len(df)} rows")
        logger.info(f"  -> Data date range: {df.index[0]} to {df.index[-1]}")
        logger.info(f"  -> Starting feature engineering pipeline...")
        
        # Create a copy to avoid modifying original
        features_df = df.copy()
        
        try:
            # Calculate features by category
            logger.info(f"  -> [1/7] Calculating momentum indicators (RSI, MACD, Stochastic, etc.)...")
            logger.info(f"      - Using last 14-25 days for: RSI_14, MACD, Stochastic, etc.")
            features_df = self._calculate_momentum_indicators(features_df)
            
            logger.info(f"  -> [2/7] Calculating trend indicators (SMA, EMA, ADX, etc.)...")
            logger.info(f"      - Using last 10-200 days for: SMA_10, SMA_20, SMA_50, SMA_200")
            features_df = self._calculate_trend_indicators(features_df)
            
            logger.info(f"  -> [3/7] Calculating volatility indicators (Bollinger Bands, ATR, etc.)...")
            logger.info(f"      - Using last 14-20 days for: BB, ATR, volatility")
            features_df = self._calculate_volatility_indicators(features_df)
            
            logger.info(f"  -> [4/7] Calculating volume indicators (OBV, CMF, etc.)...")
            logger.info(f"      - Using last 12-20 days for volume analysis")
            features_df = self._calculate_volume_indicators(features_df)
            
            logger.info(f"  -> [5/7] Calculating support/resistance levels...")
            logger.info(f"      - Using last 50 days for Fibonacci and pivot calculations")
            features_df = self._calculate_support_resistance(features_df)
            
            logger.info(f"  -> [6/7] Calculating pattern features (Doji, Hammer, etc.)...")
            logger.info(f"      - Using current and previous 1-2 days for patterns")
            features_df = self._calculate_pattern_features(features_df)
            
            logger.info(f"  -> [7/7] Calculating advanced analytics (VWAP, Sharpe, etc.)...")
            logger.info(f"      - Using last 5-20 days for returns and Sharpe ratio")
            features_df = self._calculate_advanced_analytics(features_df)
            
            # Handle NaN values intelligently
            logger.info(f"  -> Cleaning NaN values...")
            
            # Replace infinite values with NaN first
            features_df = features_df.replace([np.inf, -np.inf], np.nan)
            
            # Forward fill NaN values (limited to 5 days)
            features_df = features_df.ffill(limit=5)
            
            # Backward fill remaining NaN (for beginning of dataset)
            features_df = features_df.bfill(limit=5)
            
            # Fill any remaining NaN with 0 (safer than dropping)
            features_df = features_df.fillna(0)
            
            # Only drop rows where Close price is missing (critical)
            if 'Close' in features_df.columns:
                features_df = features_df[features_df['Close'] > 0]
            
            logger.info(f"  -> After cleaning: {len(features_df)} rows retained")
            
            logger.info(f"Feature calculation complete for {symbol}: {features_df.shape[1]} columns, {len(features_df)} rows")
            
            return features_df
            
        except Exception as e:
            logger.error(f"Error calculating features for {symbol}: {e}")
            raise
    
    def _calculate_momentum_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate momentum indicators (13 indicators)
        """
        logger.debug("Calculating momentum indicators...")
        
        # 1. RSI (Relative Strength Index) - 14 period
        df['RSI_14'] = ta.rsi(df['Close'], length=14)
        
        # 2-4. MACD (Moving Average Convergence Divergence)
        macd = ta.macd(df['Close'], fast=12, slow=26, signal=9)
        if macd is not None:
            df['MACD'] = macd['MACD_12_26_9']
            df['MACD_signal'] = macd['MACDs_12_26_9']
            df['MACD_hist'] = macd['MACDh_12_26_9']
        
        # 5. Stochastic Oscillator
        stoch = ta.stoch(df['High'], df['Low'], df['Close'], k=14, d=3)
        if stoch is not None:
            df['STOCH_k'] = stoch['STOCHk_14_3_3']
            df['STOCH_d'] = stoch['STOCHd_14_3_3']
        
        # 6. Williams %R
        df['WILLR'] = ta.willr(df['High'], df['Low'], df['Close'], length=14)
        
        # 7. CCI (Commodity Channel Index)
        df['CCI'] = ta.cci(df['High'], df['Low'], df['Close'], length=20)
        
        # 8. MFI (Money Flow Index)
        df['MFI'] = ta.mfi(df['High'], df['Low'], df['Close'], df['Volume'], length=14)
        
        # 9. ROC (Rate of Change)
        df['ROC'] = ta.roc(df['Close'], length=12)
        
        # 10. TRIX (Triple Exponential Moving Average)
        trix = ta.trix(df['Close'], length=15)
        if trix is not None:
            if isinstance(trix, pd.DataFrame):
                df['TRIX'] = trix.iloc[:, 0]  # Get first column
            else:
                df['TRIX'] = trix
        
        # 11. CMO (Chande Momentum Oscillator)
        df['CMO'] = ta.cmo(df['Close'], length=14)
        
        # 12-13. Aroon Oscillator (Aroon Up - Aroon Down)
        aroon = ta.aroon(df['High'], df['Low'], length=25)
        if aroon is not None:
            df['AROON_up'] = aroon['AROONU_25']
            df['AROON_down'] = aroon['AROOND_25']
            df['AROON_osc'] = df['AROON_up'] - df['AROON_down']
        
        # 14. Ultimate Oscillator
        df['UO'] = ta.uo(df['High'], df['Low'], df['Close'])
        
        logger.debug("Momentum indicators calculated")
        return df
    
    def _calculate_trend_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate trend indicators (11+ indicators)
        """
        logger.debug("Calculating trend indicators...")
        
        # SMAs (Simple Moving Averages) - 4 indicators
        df['SMA_10'] = ta.sma(df['Close'], length=10)
        df['SMA_20'] = ta.sma(df['Close'], length=20)
        df['SMA_50'] = ta.sma(df['Close'], length=50)
        df['SMA_200'] = ta.sma(df['Close'], length=200)
        
        # EMAs (Exponential Moving Averages) - 2 indicators
        df['EMA_12'] = ta.ema(df['Close'], length=12)
        df['EMA_26'] = ta.ema(df['Close'], length=26)
        
        # ADX (Average Directional Index)
        adx = ta.adx(df['High'], df['Low'], df['Close'], length=14)
        if adx is not None:
            df['ADX'] = adx['ADX_14']
            df['DMP'] = adx['DMP_14']  # Directional Movement Positive
            df['DMN'] = adx['DMN_14']  # Directional Movement Negative
        
        # Parabolic SAR
        psar = ta.psar(df['High'], df['Low'], df['Close'])
        if psar is not None:
            # Combine long and short values
            psar_long = psar.iloc[:, 0] if isinstance(psar, pd.DataFrame) else psar
            psar_short = psar.iloc[:, 1] if isinstance(psar, pd.DataFrame) and psar.shape[1] > 1 else None
            df['PSAR'] = psar_long.fillna(psar_short) if psar_short is not None else psar_long
        
        # Keltner Channels
        kc = ta.kc(df['High'], df['Low'], df['Close'], length=20)
        if kc is not None:
            df['KC_upper'] = kc['KCUe_20_2']
            df['KC_middle'] = kc['KCBe_20_2']
            df['KC_lower'] = kc['KCLe_20_2']
        
        # Donchian Channels
        dc = ta.donchian(df['High'], df['Low'], lower_length=20, upper_length=20)
        if dc is not None:
            df['DC_upper'] = dc['DCU_20_20']
            df['DC_middle'] = dc['DCM_20_20']
            df['DC_lower'] = dc['DCL_20_20']
        
        # Moving Average Alignment (custom)
        df['MA_alignment'] = (
            (df['SMA_10'] > df['SMA_20']).astype(int) +
            (df['SMA_20'] > df['SMA_50']).astype(int) +
            (df['SMA_50'] > df['SMA_200']).astype(int)
        ) / 3.0  # Normalize to 0-1
        
        # Trend Direction Analysis (custom)
        df['trend_direction'] = np.where(
            df['Close'] > df['SMA_50'], 1,
            np.where(df['Close'] < df['SMA_50'], -1, 0)
        )
        
        logger.debug("Trend indicators calculated")
        return df
    
    def _calculate_volatility_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate volatility indicators (5+ indicators)
        """
        logger.debug("Calculating volatility indicators...")
        
        # Bollinger Bands
        bbands = ta.bbands(df['Close'], length=20, std=2)
        if bbands is not None:
            # Get column names (pandas-ta format may vary)
            cols = bbands.columns.tolist()
            if len(cols) >= 3:
                df['BB_lower'] = bbands.iloc[:, 0]   # First column is lower
                df['BB_middle'] = bbands.iloc[:, 1]  # Second column is middle
                df['BB_upper'] = bbands.iloc[:, 2]   # Third column is upper
                if len(cols) >= 4:
                    df['BB_width'] = bbands.iloc[:, 3]  # Fourth is bandwidth
                if len(cols) >= 5:
                    df['BB_pct'] = bbands.iloc[:, 4]    # Fifth is percent B
        
        # ATR (Average True Range)
        df['ATR'] = ta.atr(df['High'], df['Low'], df['Close'], length=14)
        
        # Standard Deviation
        df['STD_20'] = df['Close'].rolling(window=20).std()
        
        # Daily Return Volatility (20-day rolling)
        returns = df['Close'].pct_change()
        df['volatility_20'] = returns.rolling(window=20).std() * np.sqrt(252)  # Annualized
        
        logger.debug("Volatility indicators calculated")
        return df
    
    def _calculate_volume_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate volume indicators (7+ indicators)
        """
        logger.debug("Calculating volume indicators...")
        
        # OBV (On Balance Volume)
        df['OBV'] = ta.obv(df['Close'], df['Volume'])
        
        # Volume SMA
        df['Volume_SMA_20'] = ta.sma(df['Volume'], length=20)
        
        # Accumulation/Distribution Line
        df['AD'] = ta.ad(df['High'], df['Low'], df['Close'], df['Volume'])
        
        # Chaikin Money Flow
        df['CMF'] = ta.cmf(df['High'], df['Low'], df['Close'], df['Volume'], length=20)
        
        # Volume Rate of Change
        df['VROC'] = ta.roc(df['Volume'], length=12)
        
        # Ease of Movement (EMV)
        df['EMV'] = ta.eom(df['High'], df['Low'], df['Close'], df['Volume'], length=14)
        
        # Volume Ratio (custom)
        df['volume_ratio'] = df['Volume'] / df['Volume_SMA_20']
        
        # Volume Trend Analysis (custom)
        df['volume_trend'] = np.where(
            df['Volume'] > df['Volume_SMA_20'], 1, -1
        )
        
        logger.debug("Volume indicators calculated")
        return df
    
    def _calculate_support_resistance(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate support/resistance levels (5+ indicators)
        """
        logger.debug("Calculating support/resistance levels...")
        
        # Pivot Points (Standard)
        df['pivot'] = (df['High'] + df['Low'] + df['Close']) / 3
        df['pivot_r1'] = 2 * df['pivot'] - df['Low']
        df['pivot_s1'] = 2 * df['pivot'] - df['High']
        df['pivot_r2'] = df['pivot'] + (df['High'] - df['Low'])
        df['pivot_s2'] = df['pivot'] - (df['High'] - df['Low'])
        
        # Fibonacci Retracement Levels (using recent high/low)
        window = 50
        rolling_high = df['High'].rolling(window=window).max()
        rolling_low = df['Low'].rolling(window=window).min()
        diff = rolling_high - rolling_low
        
        df['fib_0.236'] = rolling_high - 0.236 * diff
        df['fib_0.382'] = rolling_high - 0.382 * diff
        df['fib_0.500'] = rolling_high - 0.500 * diff
        df['fib_0.618'] = rolling_high - 0.618 * diff
        
        # Position in Range Analysis (custom)
        df['price_position'] = (df['Close'] - rolling_low) / (diff + 1e-10)
        
        logger.debug("Support/resistance levels calculated")
        return df
    
    def _calculate_pattern_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate pattern recognition features (5+ features)
        """
        logger.debug("Calculating pattern features...")
        
        # CDL patterns using pandas-ta
        # Doji
        doji = ta.cdl_doji(df['Open'], df['High'], df['Low'], df['Close'])
        if doji is not None:
            if isinstance(doji, pd.DataFrame):
                df['CDL_DOJI'] = doji.iloc[:, 0].fillna(0).astype(int)
            else:
                df['CDL_DOJI'] = doji.fillna(0).astype(int)
        else:
            df['CDL_DOJI'] = 0
        
        # Hammer
        hammer = ta.cdl_pattern(df['Open'], df['High'], df['Low'], df['Close'], name='hammer')
        if hammer is not None:
            if isinstance(hammer, pd.DataFrame):
                df['CDL_HAMMER'] = hammer.iloc[:, 0].fillna(0).astype(int)
            else:
                df['CDL_HAMMER'] = hammer.fillna(0).astype(int)
        else:
            df['CDL_HAMMER'] = 0
        
        # Price patterns (custom simple patterns)
        # Higher highs / Lower lows
        df['higher_high'] = (df['High'] > df['High'].shift(1)).astype(int)
        df['lower_low'] = (df['Low'] < df['Low'].shift(1)).astype(int)
        
        # Gap detection
        df['gap_up'] = (df['Low'] > df['High'].shift(1)).astype(int)
        df['gap_down'] = (df['High'] < df['Low'].shift(1)).astype(int)
        
        # Engulfing patterns (simplified)
        df['bullish_engulf'] = (
            (df['Close'] > df['Open']) &
            (df['Open'] < df['Close'].shift(1)) &
            (df['Close'] > df['Open'].shift(1))
        ).astype(int)
        
        df['bearish_engulf'] = (
            (df['Close'] < df['Open']) &
            (df['Open'] > df['Close'].shift(1)) &
            (df['Close'] < df['Open'].shift(1))
        ).astype(int)
        
        logger.debug("Pattern features calculated")
        return df
    
    def _calculate_advanced_analytics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate advanced analytics (8+ features)
        """
        logger.debug("Calculating advanced analytics...")
        
        # Price-to-SMA Ratios
        df['price_to_sma_10'] = df['Close'] / (df['SMA_10'] + 1e-10)
        df['price_to_sma_50'] = df['Close'] / (df['SMA_50'] + 1e-10)
        df['price_to_sma_200'] = df['Close'] / (df['SMA_200'] + 1e-10)
        
        # RSI Divergence Analysis (simplified)
        price_trend = (df['Close'] - df['Close'].shift(5)) > 0
        rsi_trend = (df['RSI_14'] - df['RSI_14'].shift(5)) > 0
        df['rsi_divergence'] = (price_trend != rsi_trend).astype(int)
        
        # MACD Histogram Analysis
        df['macd_hist_increasing'] = (df['MACD_hist'] > df['MACD_hist'].shift(1)).astype(int)
        
        # BB Position Analysis
        df['bb_position'] = (df['Close'] - df['BB_lower']) / (df['BB_upper'] - df['BB_lower'] + 1e-10)
        
        # VWAP (Volume Weighted Average Price) - daily reset
        df['VWAP'] = ta.vwap(df['High'], df['Low'], df['Close'], df['Volume'])
        
        # Daily Return Analysis
        df['daily_return'] = df['Close'].pct_change()
        df['daily_return_ma_5'] = df['daily_return'].rolling(window=5).mean()
        
        # Sharpe Ratio (20-day rolling)
        returns = df['daily_return']
        df['sharpe_20'] = (
            returns.rolling(window=20).mean() /
            (returns.rolling(window=20).std() + 1e-10)
        ) * np.sqrt(252)
        
        # Beta and Alpha (vs market - simplified using 20-day correlation)
        # Note: For true beta, we'd need market index data
        # Here we use autocorrelation as proxy
        df['returns_autocorr'] = returns.rolling(window=20).apply(
            lambda x: x.autocorr(), raw=False
        )
        
        logger.debug("Advanced analytics calculated")
        return df
    
    def save_features(self, df: pd.DataFrame, symbol: str):
        """
        Calculate and save LIVE/CURRENT features only (latest values)
        
        Args:
            df: DataFrame with features
            symbol: Stock symbol
        """
        import json
        
        if df.empty:
            logger.error(f"Cannot save features for {symbol}: DataFrame is empty")
            return
        
        # Get ONLY the LATEST (most recent/current) row
        latest_features = df.iloc[-1].to_dict()
        latest_date = str(df.index[-1])
        
        # Calculate data freshness (handle timezone-aware dates)
        latest_timestamp = pd.to_datetime(df.index[-1])
        # Remove timezone if present
        if hasattr(latest_timestamp, 'tz') and latest_timestamp.tz is not None:
            latest_timestamp = latest_timestamp.tz_localize(None)
        
        days_old = (pd.Timestamp.now() - latest_timestamp).days
        
        # Prepare LIVE features data (current values only)
        live_data = {
            'symbol': symbol,
            'fetch_time': str(pd.Timestamp.now()),
            'latest_date': latest_date,
            'data_freshness_days': days_old,
            'current_price': float(latest_features.get('Close', 0)),
            'current_features': latest_features,
            'total_features': len(df.columns),
            'feature_calculation_periods': {
                'RSI_14': 'Last 14 days',
                'MACD': 'Last 12-26 days',
                'SMA_10': 'Last 10 days',
                'SMA_20': 'Last 20 days',
                'SMA_50': 'Last 50 days',
                'SMA_200': 'Last 200 days',
                'BB_bands': 'Last 20 days',
                'ATR_14': 'Last 14 days',
                'OBV': 'Cumulative (all historical data)',
                'pivot_points': 'Current day High/Low/Close',
                'fibonacci': 'Last 50 days High/Low range'
            }
        }
        
        # Save to JSON (live features only)
        json_path = self.feature_cache_dir / f"{symbol}_features.json"
        
        try:
            with open(json_path, 'w') as f:
                json.dump(live_data, f, indent=2, default=str)
            
            logger.info(f"Saved LIVE features for {symbol} to {json_path}")
            logger.info(f"Current price: {live_data['current_price']:.2f}, Total features: {live_data['total_features']}")
            
            # Print current indicators to console
            print(f"\n{'='*80}")
            print(f"LIVE FEATURES FOR {symbol} (Updated: {live_data['fetch_time']})")
            print(f"{'='*80}")
            print(f"\nCURRENT PRICE: ₹{live_data['current_price']:.2f}")
            print(f"Latest Date: {latest_date}")
            print(f"Data Freshness: {days_old} days old {'[WARNING: STALE DATA!]' if days_old > 7 else '[OK]'}")
            print(f"\nKEY INDICATORS (Current Values):")
            print(f"  RSI_14:        {latest_features.get('RSI_14', 0):.2f}")
            print(f"  MACD:          {latest_features.get('MACD', 0):.4f}")
            print(f"  MACD_signal:   {latest_features.get('MACD_signal', 0):.4f}")
            print(f"  SMA_10:        ₹{latest_features.get('SMA_10', 0):.2f}")
            print(f"  SMA_20:        ₹{latest_features.get('SMA_20', 0):.2f}")
            print(f"  SMA_50:        ₹{latest_features.get('SMA_50', 0):.2f}")
            print(f"  SMA_200:       ₹{latest_features.get('SMA_200', 0):.2f}")
            print(f"  BB_upper:      ₹{latest_features.get('BB_upper', 0):.2f}")
            print(f"  BB_middle:     ₹{latest_features.get('BB_middle', 0):.2f}")
            print(f"  BB_lower:      ₹{latest_features.get('BB_lower', 0):.2f}")
            print(f"  ATR_14:        {latest_features.get('ATR', 0):.2f}")
            print(f"  Volume:        {latest_features.get('Volume', 0):,.0f}")
            print(f"  OBV:           {latest_features.get('OBV', 0):,.0f}")
            print(f"  ADX:           {latest_features.get('ADX', 0):.2f}")
            print(f"\nTREND ANALYSIS:")
            print(f"  Price/SMA_50:  {latest_features.get('price_to_sma_50', 0):.4f} ({'Above' if latest_features.get('price_to_sma_50', 0) > 1 else 'Below'} 50-day avg)")
            print(f"  Price/SMA_200: {latest_features.get('price_to_sma_200', 0):.4f} ({'Above' if latest_features.get('price_to_sma_200', 0) > 1 else 'Below'} 200-day avg)")
            print(f"  MA_alignment:  {latest_features.get('MA_alignment', 0):.2f} (0=bearish, 1=bullish)")
            print(f"  Trend:         {'Uptrend' if latest_features.get('trend_direction', 0) > 0 else 'Downtrend'}")
            print(f"\nMOMENTUM:")
            print(f"  RSI Status:    {'Overbought' if latest_features.get('RSI_14', 50) > 70 else 'Oversold' if latest_features.get('RSI_14', 50) < 30 else 'Neutral'}")
            print(f"  MACD Signal:   {'Bullish' if latest_features.get('MACD_hist', 0) > 0 else 'Bearish'}")
            print(f"\nFEATURE CALCULATION PERIODS:")
            print(f"  RSI_14:      Based on last 14 days")
            print(f"  MACD:        Based on last 12-26 days")
            print(f"  SMA_10:      Based on last 10 days")
            print(f"  SMA_20:      Based on last 20 days")
            print(f"  SMA_50:      Based on last 50 days")
            print(f"  SMA_200:     Based on last 200 days")
            print(f"  BB:          Based on last 20 days")
            print(f"  OBV:         Cumulative (all data)")
            print(f"{'='*80}\n")
            
        except Exception as e:
            logger.error(f"Error saving features for {symbol}: {e}")
            raise
    
    def load_features(self, symbol: str) -> dict:
        """
        Load LIVE features from cache (current values only)
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with current features or empty dict
        """
        import json
        
        json_path = self.feature_cache_dir / f"{symbol}_features.json"
        
        if not json_path.exists():
            logger.warning(f"No feature cache found for {symbol}")
            return {}
        
        try:
            with open(json_path, 'r') as f:
                live_data = json.load(f)
            
            logger.info(f"Loaded LIVE features for {symbol}")
            logger.info(f"Current price: {live_data.get('current_price', 0):.2f}")
            
            return live_data
        except Exception as e:
            logger.error(f"Error loading features for {symbol}: {e}")
            return {}
    
    def get_feature_columns(self) -> List[str]:
        """
        Get list of all feature column names
        
        Returns:
            List of feature column names
        """
        # This returns the expected feature columns (excluding OHLCV)
        base_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        
        # All other columns are features (this is populated after calculation)
        # For now, return a representative list
        feature_cols = [
            'RSI_14', 'MACD', 'MACD_signal', 'MACD_hist',
            'STOCH_k', 'STOCH_d', 'WILLR', 'CCI', 'MFI',
            'ROC', 'TRIX', 'CMO', 'AROON_up', 'AROON_down', 'AROON_osc', 'UO',
            'SMA_10', 'SMA_20', 'SMA_50', 'SMA_200', 'EMA_12', 'EMA_26',
            'ADX', 'DMP', 'DMN', 'PSAR', 'KC_upper', 'KC_middle', 'KC_lower',
            'DC_upper', 'DC_middle', 'DC_lower', 'MA_alignment', 'trend_direction',
            'BB_upper', 'BB_middle', 'BB_lower', 'BB_width', 'BB_pct',
            'ATR', 'STD_20', 'volatility_20',
            'OBV', 'Volume_SMA_20', 'AD', 'CMF', 'VROC', 'EMV', 'volume_ratio', 'volume_trend',
            'pivot', 'pivot_r1', 'pivot_s1', 'pivot_r2', 'pivot_s2',
            'fib_0.236', 'fib_0.382', 'fib_0.500', 'fib_0.618', 'price_position',
            'CDL_DOJI', 'CDL_HAMMER', 'higher_high', 'lower_low',
            'gap_up', 'gap_down', 'bullish_engulf', 'bearish_engulf',
            'price_to_sma_10', 'price_to_sma_50', 'price_to_sma_200',
            'rsi_divergence', 'macd_hist_increasing', 'bb_position',
            'VWAP', 'daily_return', 'daily_return_ma_5', 'sharpe_20', 'returns_autocorr'
        ]
        
        return feature_cols


# Convenience functions
def calculate_features(df: pd.DataFrame, symbol: str = "UNKNOWN") -> pd.DataFrame:
    """
    Quick function to calculate all features
    
    Args:
        df: DataFrame with OHLCV data
        symbol: Stock symbol
        
    Returns:
        DataFrame with features
    """
    engineer = FeatureEngineer()
    return engineer.calculate_all_features(df, symbol)


if __name__ == "__main__":
    # Test feature engineering
    from core.data_ingest import fetch_symbol
    
    logger.info("Testing FeatureEngineer...")
    
    symbol = "AAPL"
    df = fetch_symbol(symbol, period="1y")
    
    if not df.empty:
        engineer = FeatureEngineer()
        features_df = engineer.calculate_all_features(df, symbol)
        
        print(f"\nOriginal data shape: {df.shape}")
        print(f"Features data shape: {features_df.shape}")
        print(f"\nFeature columns ({features_df.shape[1]}):")
        print(features_df.columns.tolist())
        print(f"\nSample features (last 5 rows):")
        print(features_df.tail())
        
        # Save features
        engineer.save_features(features_df, symbol)
        
        # Test loading
        loaded_features = engineer.load_features(symbol)
        print(f"\nLoaded features shape: {loaded_features.shape}")
    
    logger.info("FeatureEngineer test complete!")

