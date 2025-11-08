"""
Enhanced Data Ingestion - Fetches ALL available yfinance data
This module extends the basic data_ingest.py to include ALL yfinance features
"""

import time
import yfinance as yf
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Optional, List, Union
from datetime import datetime

from core.config import DATA_CACHE_DIR, HISTORICAL_PERIOD
from core.utils import setup_logger

logger = setup_logger(__name__, "data_ingest_enhanced.log")


class EnhancedDataIngester:
    """
    Enhanced data ingester that fetches ALL available yfinance data
    Including: OHLCV, fundamentals, analyst data, ownership, earnings, options, etc.
    """
    
    def __init__(self, cache_dir: Path = DATA_CACHE_DIR):
        """Initialize Enhanced Data Ingester"""
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"EnhancedDataIngester initialized with cache dir: {cache_dir}")
    
    def fetch_live_data(
        self,
        symbols: Union[str, List[str]],
        period: str = HISTORICAL_PERIOD,
        interval: str = "1d",
        retry_count: int = 3,
        backoff_factor: float = 2.0
    ) -> pd.DataFrame:
        """
        Fetch live stock data from Yahoo Finance with exponential backoff
        (Compatible with basic DataIngester)
        
        Args:
            symbols: Stock symbol(s) to fetch
            period: Time period (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max)
            interval: Data interval (1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo)
            retry_count: Number of retry attempts
            backoff_factor: Exponential backoff multiplier
            
        Returns:
            DataFrame with OHLCV data
        """
        if isinstance(symbols, list):
            symbol = symbols[0] if len(symbols) == 1 else " ".join(symbols)
        else:
            symbol = symbols
        
        for attempt in range(retry_count):
            try:
                logger.info(f"Fetching data for {symbol}, period={period}, interval={interval}")
                
                logger.info(f"  -> Connecting to Yahoo Finance API...")
                ticker = yf.Ticker(symbol)
                logger.info(f"  -> Downloading {period} of {interval} data...")
                df = ticker.history(period=period, interval=interval)
                logger.info(f"  -> Download complete! Received {len(df)} rows")
                
                if df.empty:
                    logger.warning(f"No data returned for {symbol}")
                    return pd.DataFrame()
                
                # Validate required columns
                required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
                if not all(col in df.columns for col in required_cols):
                    logger.error(f"Missing required columns for {symbol}")
                    return pd.DataFrame()
                
                # Clean data
                df = self._clean_data(df)
                
                logger.info(f"Successfully fetched {len(df)} rows for {symbol}")
                return df
                
            except Exception as e:
                wait_time = backoff_factor ** attempt
                logger.warning(f"Attempt {attempt + 1}/{retry_count} failed for {symbol}: {e}")
                
                if attempt < retry_count - 1:
                    logger.info(f"Retrying in {wait_time:.1f} seconds...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Failed to fetch data for {symbol} after {retry_count} attempts")
                    return pd.DataFrame()
        
        return pd.DataFrame()
    
    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and prepare data
        
        Args:
            df: Raw dataframe
            
        Returns:
            Cleaned dataframe
        """
        # Remove timezone info from index if present
        if df.index.tzinfo is not None:
            df.index = df.index.tz_localize(None)
        
        # Remove any duplicate indices
        df = df[~df.index.duplicated(keep='first')]
        
        # Forward fill missing values (limited to 5 days)
        df = df.ffill(limit=5)
        
        # Drop remaining NaN values
        df = df.dropna()
        
        # Ensure positive prices and volumes
        numeric_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in numeric_cols:
            if col in df.columns:
                df = df[df[col] > 0]
        
        # Sort by date
        df = df.sort_index()
        
        return df
    
    def update_cache(
        self,
        symbols: List[str],
        period: str = HISTORICAL_PERIOD,
        force_update: bool = False
    ) -> dict:
        """
        Update local cache for multiple symbols
        
        Args:
            symbols: List of stock symbols
            period: Time period to fetch
            force_update: Force update even if cache is recent
            
        Returns:
            Dictionary with update status for each symbol
        """
        from tqdm import tqdm
        results = {}
        
        logger.info(f"Updating cache for {len(symbols)} symbols...")
        
        for symbol in tqdm(symbols, desc="Updating cache"):
            try:
                from datetime import timedelta
                json_path = self.cache_dir / f"{symbol}_all_data.json"
                
                # Check if cache needs update
                if not force_update and json_path.exists():
                    cache_age = datetime.now() - datetime.fromtimestamp(json_path.stat().st_mtime)
                    if cache_age < timedelta(hours=1):
                        logger.info(f"Cache for {symbol} is recent, skipping update")
                        results[symbol] = "skipped"
                        continue
                
                # Fetch fresh data
                all_data = self.fetch_all_data(symbol, period=period)
                df = all_data.get('price_history', pd.DataFrame())
                
                if df.empty:
                    results[symbol] = "failed"
                    continue
                
                # Save to cache as JSON only
                import json
                json_path = self.cache_dir / f"{symbol}_all_data.json"
                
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
                
                logger.info(f"Cached {len(df)} rows for {symbol} to {json_path}")
                results[symbol] = "success"
                
                # Rate limiting to avoid overwhelming Yahoo Finance
                time.sleep(0.5)
                
            except Exception as e:
                logger.error(f"Error updating cache for {symbol}: {e}")
                results[symbol] = "error"
        
        logger.info(f"Cache update complete. Results: {results}")
        return results
    
    def get_cached_data(
        self,
        symbol: str,
        max_age_hours: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Retrieve cached data for a symbol from JSON
        
        Args:
            symbol: Stock symbol
            max_age_hours: Maximum age of cache in hours (None = no limit)
            
        Returns:
            Cached DataFrame or empty DataFrame if not found/stale
        """
        import json
        from datetime import timedelta
        
        json_path = self.cache_dir / f"{symbol}_all_data.json"
        
        if not json_path.exists():
            logger.warning(f"No cache found for {symbol}")
            return pd.DataFrame()
        
        # Check cache age
        if max_age_hours is not None:
            cache_age = datetime.now() - datetime.fromtimestamp(json_path.stat().st_mtime)
            if cache_age > timedelta(hours=max_age_hours):
                logger.warning(f"Cache for {symbol} is stale (age: {cache_age})")
                return pd.DataFrame()
        
        try:
            with open(json_path, 'r') as f:
                json_data = json.load(f)
            
            # Extract price history from JSON
            price_history = json_data.get('price_history', [])
            
            if not price_history:
                logger.warning(f"No price history in cache for {symbol}")
                return pd.DataFrame()
            
            # Reconstruct DataFrame
            df = pd.DataFrame(price_history)
            
            # Set Date as index if it exists
            if 'Date' in df.columns:
                df['Date'] = pd.to_datetime(df['Date'])
                df.set_index('Date', inplace=True)
            
            logger.info(f"Loaded {len(df)} rows from JSON cache for {symbol}")
            return df
        except Exception as e:
            logger.error(f"Error reading cache for {symbol}: {e}")
            return pd.DataFrame()
    
    def get_latest_price(self, symbol: str) -> Optional[float]:
        """
        Get the latest price for a symbol
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Latest close price or None
        """
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period="1d", interval="1m")
            
            if data.empty:
                logger.warning(f"No latest price data for {symbol}")
                return None
            
            latest_price = data['Close'].iloc[-1]
            logger.info(f"Latest price for {symbol}: {latest_price:.2f}")
            return float(latest_price)
            
        except Exception as e:
            logger.error(f"Error fetching latest price for {symbol}: {e}")
            return None
    
    def get_multiple_symbols(
        self,
        symbols: List[str],
        use_cache: bool = True,
        update_if_missing: bool = True
    ) -> dict:
        """
        Get data for multiple symbols
        
        Args:
            symbols: List of stock symbols
            use_cache: Whether to use cached data
            update_if_missing: Update cache if data is missing
            
        Returns:
            Dictionary mapping symbols to DataFrames
        """
        data_dict = {}
        
        for symbol in symbols:
            if use_cache:
                df = self.get_cached_data(symbol)
                
                if df.empty and update_if_missing:
                    logger.info(f"Cache miss for {symbol}, fetching fresh data")
                    df = self.fetch_live_data(symbol)
                    
                    if not df.empty:
                        from core.config import get_symbol_cache_path
                        cache_path = get_symbol_cache_path(symbol)
                        df.to_parquet(cache_path, compression='snappy')
            else:
                df = self.fetch_live_data(symbol)
            
            data_dict[symbol] = df
        
        return data_dict
    
    def fetch_all_data(
        self,
        symbol: str,
        period: str = HISTORICAL_PERIOD,
        include_fundamentals: bool = True,
        include_analyst: bool = True,
        include_ownership: bool = True,
        include_earnings: bool = True,
        include_options: bool = False,  # Can be slow
        include_news: bool = True
    ) -> Dict:
        """
        Fetch ALL available data for a symbol
        
        Args:
            symbol: Stock symbol
            period: Historical period for price data
            include_fundamentals: Fetch financial statements
            include_analyst: Fetch analyst recommendations
            include_ownership: Fetch ownership data
            include_earnings: Fetch earnings data
            include_options: Fetch options data (can be slow)
            include_news: Fetch recent news
            
        Returns:
            Dictionary containing all available data
        """
        logger.info(f"Fetching ALL data for {symbol}...")
        
        ticker = yf.Ticker(symbol)
        all_data = {}
        
        # 1. OHLCV Price Data (Primary)
        try:
            logger.info(f"  [1/10] Fetching price history...")
            all_data['price_history'] = ticker.history(period=period)
            all_data['price_history_metadata'] = {
                'rows': len(all_data['price_history']),
                'start_date': str(all_data['price_history'].index[0]) if not all_data['price_history'].empty else None,
                'end_date': str(all_data['price_history'].index[-1]) if not all_data['price_history'].empty else None
            }
            logger.info(f"    [OK] Price history: {len(all_data['price_history'])} rows")
        except Exception as e:
            logger.error(f"    [ERROR] Error fetching price history: {e}")
            all_data['price_history'] = pd.DataFrame()
        
        # 2. Company Information
        try:
            logger.info(f"  [2/10] Fetching company info...")
            all_data['info'] = ticker.info
            logger.info(f"    [OK] Company info: {len(all_data['info'])} fields")
            
            # Extract key metrics
            all_data['key_metrics'] = self._extract_key_metrics(all_data['info'])
        except Exception as e:
            logger.error(f"    [ERROR] Error fetching company info: {e}")
            all_data['info'] = {}
            all_data['key_metrics'] = {}
        
        # 3. Fundamental Data
        if include_fundamentals:
            logger.info(f"  [3/10] Fetching fundamental data...")
            try:
                all_data['financials'] = ticker.financials
                all_data['quarterly_financials'] = ticker.quarterly_financials
                all_data['balance_sheet'] = ticker.balance_sheet
                all_data['quarterly_balance_sheet'] = ticker.quarterly_balance_sheet
                all_data['cashflow'] = ticker.cashflow
                all_data['quarterly_cashflow'] = ticker.quarterly_cashflow
                logger.info(f"    [OK] Fundamentals fetched")
            except Exception as e:
                logger.error(f"    [ERROR] Error fetching fundamentals: {e}")
                all_data['financials'] = pd.DataFrame()
        else:
            logger.info(f"  [3/10] Skipping fundamentals...")
        
        # 4. Analyst Data
        if include_analyst:
            logger.info(f"  [4/10] Fetching analyst data...")
            try:
                all_data['recommendations'] = ticker.recommendations
                all_data['analyst_price_targets'] = ticker.analyst_price_targets  # Fixed: plural
                all_data['earnings_estimate'] = ticker.earnings_estimate
                all_data['revenue_estimate'] = ticker.revenue_estimate
                logger.info(f"    [OK] Analyst data fetched")
            except Exception as e:
                logger.error(f"    [ERROR] Error fetching analyst data: {e}")
                all_data['recommendations'] = pd.DataFrame()
        else:
            logger.info(f"  [4/10] Skipping analyst data...")
        
        # 5. Ownership Data
        if include_ownership:
            logger.info(f"  [5/10] Fetching ownership data...")
            try:
                all_data['major_holders'] = ticker.major_holders
                all_data['institutional_holders'] = ticker.institutional_holders
                all_data['mutualfund_holders'] = ticker.mutualfund_holders
                all_data['insider_transactions'] = ticker.insider_transactions
                all_data['insider_roster_holders'] = ticker.insider_roster_holders
                logger.info(f"    [OK] Ownership data fetched")
            except Exception as e:
                logger.error(f"    [ERROR] Error fetching ownership: {e}")
                all_data['major_holders'] = pd.DataFrame()
        else:
            logger.info(f"  [5/10] Skipping ownership data...")
        
        # 6. Earnings Data
        if include_earnings:
            logger.info(f"  [6/10] Fetching earnings data...")
            try:
                all_data['earnings'] = ticker.earnings
                all_data['quarterly_earnings'] = ticker.quarterly_earnings
                all_data['earnings_dates'] = ticker.earnings_dates
                all_data['earnings_history'] = ticker.earnings_history
                logger.info(f"    [OK] Earnings data fetched")
            except Exception as e:
                logger.error(f"    [ERROR] Error fetching earnings: {e}")
                all_data['earnings'] = pd.DataFrame()
        else:
            logger.info(f"  [6/10] Skipping earnings data...")
        
        # 7. Corporate Actions
        try:
            logger.info(f"  [7/10] Fetching corporate actions...")
            all_data['actions'] = ticker.actions
            all_data['dividends'] = ticker.dividends
            all_data['splits'] = ticker.splits
            logger.info(f"    [OK] Corporate actions fetched")
        except Exception as e:
            logger.error(f"    [ERROR] Error fetching corporate actions: {e}")
            all_data['actions'] = pd.DataFrame()
        
        # 8. Options Data (Optional - can be slow)
        if include_options:
            logger.info(f"  [8/10] Fetching options data...")
            try:
                all_data['options_dates'] = ticker.options
                all_data['options_chains'] = {}
                
                # Fetch first 3 expiration dates
                for date in list(ticker.options)[:3]:
                    opt = ticker.option_chain(date)
                    all_data['options_chains'][date] = {
                        'calls': opt.calls,
                        'puts': opt.puts
                    }
                logger.info(f"    [OK] Options data fetched ({len(all_data['options_chains'])} expirations)")
            except Exception as e:
                logger.error(f"    [ERROR] Error fetching options: {e}")
                all_data['options_dates'] = []
        else:
            logger.info(f"  [8/10] Skipping options data...")
        
        # 9. Calendar & Events
        try:
            logger.info(f"  [9/10] Fetching calendar...")
            all_data['calendar'] = ticker.calendar
            logger.info(f"    [OK] Calendar fetched")
        except Exception as e:
            logger.error(f"    [ERROR] Error fetching calendar: {e}")
            all_data['calendar'] = {}
        
        # 10. News
        if include_news:
            logger.info(f"  [10/10] Fetching news...")
            try:
                all_data['news'] = ticker.news
                logger.info(f"    [OK] News fetched ({len(all_data['news'])} articles)")
            except Exception as e:
                logger.error(f"    [ERROR] Error fetching news: {e}")
                all_data['news'] = []
        else:
            logger.info(f"  [10/10] Skipping news...")
        
        # Add metadata
        all_data['metadata'] = {
            'symbol': symbol,
            'fetch_timestamp': datetime.now().isoformat(),
            'period': period
        }
        
        logger.info(f"[OK] ALL data fetched for {symbol}")
        return all_data
    
    def _extract_key_metrics(self, info: Dict) -> Dict:
        """
        Extract key financial metrics from company info
        
        Args:
            info: Company info dictionary
            
        Returns:
            Dictionary of key metrics
        """
        key_fields = [
            # Valuation
            'marketCap', 'enterpriseValue', 'priceToBook', 'priceToSalesTrailing12Months',
            'enterpriseToRevenue', 'enterpriseToEbitda',
            
            # Profitability
            'profitMargins', 'operatingMargins', 'returnOnAssets', 'returnOnEquity',
            
            # Financial Health
            'totalCash', 'totalDebt', 'debtToEquity', 'currentRatio', 'quickRatio',
            
            # Earnings
            'trailingEps', 'forwardEps', 'trailingPE', 'forwardPE', 'pegRatio',
            
            # Dividends
            'dividendRate', 'dividendYield', 'payoutRatio', 'fiveYearAvgDividendYield',
            
            # Growth
            'revenueGrowth', 'earningsGrowth', 'earningsQuarterlyGrowth',
            
            # Trading
            'beta', 'fiftyTwoWeekLow', 'fiftyTwoWeekHigh', 'fiftyDayAverage', 
            'twoHundredDayAverage', 'averageVolume', 'averageVolume10days',
            
            # Analyst
            'targetHighPrice', 'targetLowPrice', 'targetMeanPrice', 'targetMedianPrice',
            'recommendationMean', 'recommendationKey', 'numberOfAnalystOpinions',
            
            # Company Info
            'sector', 'industry', 'country', 'fullTimeEmployees',
            'website', 'longBusinessSummary'
        ]
        
        metrics = {}
        for field in key_fields:
            if field in info:
                metrics[field] = info[field]
        
        return metrics
    
    def create_enhanced_features_df(self, all_data: Dict) -> pd.DataFrame:
        """
        Create enhanced features DataFrame combining price data + fundamentals
        
        Args:
            all_data: Dictionary from fetch_all_data()
            
        Returns:
            Enhanced DataFrame with all features
        """
        logger.info("Creating enhanced features DataFrame...")
        
        # Start with price history
        df = all_data['price_history'].copy()
        
        if df.empty:
            logger.warning("No price data available")
            return df
        
        # Add fundamental ratios as constant columns (from latest info)
        info = all_data.get('info', {})
        
        # Add valuation metrics
        df['PE_ratio'] = info.get('trailingPE', np.nan)
        df['Forward_PE'] = info.get('forwardPE', np.nan)
        df['PB_ratio'] = info.get('priceToBook', np.nan)
        df['PS_ratio'] = info.get('priceToSalesTrailing12Months', np.nan)
        
        # Add profitability metrics
        df['Profit_Margin'] = info.get('profitMargins', np.nan)
        df['Operating_Margin'] = info.get('operatingMargins', np.nan)
        df['ROE'] = info.get('returnOnEquity', np.nan)
        df['ROA'] = info.get('returnOnAssets', np.nan)
        
        # Add financial health
        df['Debt_to_Equity'] = info.get('debtToEquity', np.nan)
        df['Current_Ratio'] = info.get('currentRatio', np.nan)
        df['Quick_Ratio'] = info.get('quickRatio', np.nan)
        
        # Add growth metrics
        df['Revenue_Growth'] = info.get('revenueGrowth', np.nan)
        df['Earnings_Growth'] = info.get('earningsGrowth', np.nan)
        
        # Add dividend info
        df['Dividend_Yield'] = info.get('dividendYield', np.nan)
        df['Payout_Ratio'] = info.get('payoutRatio', np.nan)
        
        # Add market metrics
        df['Beta'] = info.get('beta', np.nan)
        df['Market_Cap'] = info.get('marketCap', np.nan)
        
        # Add analyst data
        df['Target_Mean_Price'] = info.get('targetMeanPrice', np.nan)
        df['Recommendation_Mean'] = info.get('recommendationMean', np.nan)
        df['Num_Analysts'] = info.get('numberOfAnalystOpinions', np.nan)
        
        logger.info(f"Enhanced features created: {df.shape[1]} columns")
        return df
    
    def save_all_data(self, symbol: str, all_data: Dict):
        """
        Save all fetched data to disk as JSON
        
        Args:
            symbol: Stock symbol
            all_data: Dictionary from fetch_all_data()
        """
        import json
        
        json_path = self.cache_dir / f"{symbol}_all_data.json"
        df = all_data.get('price_history', pd.DataFrame())
        
        # Filter out bid/ask fields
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
        
        logger.info(f"All data saved to {json_path}")
    
    def load_all_data(self, symbol: str) -> Optional[Dict]:
        """
        Load all data from disk (JSON format)
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary of all data or None
        """
        import json
        
        json_path = self.cache_dir / f"{symbol}_all_data.json"
        
        if not json_path.exists():
            logger.warning(f"No saved data found for {symbol}")
            return None
        
        try:
            with open(json_path, 'r') as f:
                all_data = json.load(f)
            
            logger.info(f"All data loaded from {json_path}")
            return all_data
        except Exception as e:
            logger.error(f"Error loading data for {symbol}: {e}")
            return None


# Convenience functions for compatibility
def fetch_symbol(symbol: str, period: str = HISTORICAL_PERIOD) -> pd.DataFrame:
    """
    Quick function to fetch data for a single symbol
    
    Args:
        symbol: Stock symbol
        period: Time period
        
    Returns:
        DataFrame with OHLCV data
    """
    ingester = EnhancedDataIngester()
    return ingester.fetch_live_data(symbol, period=period)


def update_all_symbols(symbols: List[str]) -> dict:
    """
    Update cache for all symbols
    
    Args:
        symbols: List of symbols to update
        
    Returns:
        Update status dictionary
    """
    ingester = EnhancedDataIngester()
    return ingester.update_cache(symbols)


# Alias for backward compatibility
DataIngester = EnhancedDataIngester


# Convenience function for ALL data
def fetch_all_yfinance_data(symbol: str, save: bool = True) -> Dict:
    """
    Convenience function to fetch all yfinance data
    
    Args:
        symbol: Stock symbol
        save: Save to disk
        
    Returns:
        Dictionary with all data
    """
    ingester = EnhancedDataIngester()
    
    all_data = ingester.fetch_all_data(
        symbol,
        include_fundamentals=True,
        include_analyst=True,
        include_ownership=True,
        include_earnings=True,
        include_options=False,  # Skip options to keep it fast
        include_news=True
    )
    
    if save:
        ingester.save_all_data(symbol, all_data)
    
    return all_data


if __name__ == "__main__":
    # Demo: Fetch ALL data for AAPL
    logger.info("="*80)
    logger.info("ENHANCED DATA INGESTION DEMO")
    logger.info("="*80)
    
    symbol = "AAPL"
    
    ingester = EnhancedDataIngester()
    
    # Fetch everything
    all_data = ingester.fetch_all_data(
        symbol,
        include_fundamentals=True,
        include_analyst=True,
        include_ownership=True,
        include_earnings=True,
        include_options=False,
        include_news=True
    )
    
    # Show what we got
    print(f"\n{'='*80}")
    print(f"DATA FETCHED FOR {symbol}")
    print(f"{'='*80}")
    
    print(f"\n1. Price History: {len(all_data['price_history'])} rows")
    print(f"   Columns: {all_data['price_history'].columns.tolist()}")
    
    print(f"\n2. Company Info: {len(all_data['info'])} fields")
    print(f"   Sample fields: {list(all_data['info'].keys())[:10]}")
    
    print(f"\n3. Key Metrics: {len(all_data['key_metrics'])} metrics extracted")
    for key, value in list(all_data['key_metrics'].items())[:10]:
        print(f"   {key}: {value}")
    
    if 'financials' in all_data:
        print(f"\n4. Financials: {all_data['financials'].shape if not all_data['financials'].empty else 'No data'}")
    
    if 'recommendations' in all_data:
        print(f"\n5. Analyst Recommendations: {len(all_data['recommendations']) if not all_data['recommendations'].empty else 0} records")
    
    if 'major_holders' in all_data:
        print(f"\n6. Major Holders: {len(all_data['major_holders']) if not all_data['major_holders'].empty else 0} holders")
    
    if 'earnings' in all_data:
        print(f"\n7. Earnings: {len(all_data['earnings']) if not all_data['earnings'].empty else 0} years")
    
    if 'news' in all_data:
        print(f"\n8. News: {len(all_data['news'])} articles")
        if all_data['news']:
            print(f"   Latest: {all_data['news'][0].get('title', 'N/A')}")
    
    # Create enhanced features
    enhanced_df = ingester.create_enhanced_features_df(all_data)
    print(f"\n9. Enhanced Features DataFrame: {enhanced_df.shape}")
    print(f"   Columns: {enhanced_df.columns.tolist()}")
    
    # Save
    ingester.save_all_data(symbol, all_data)
    
    print(f"\n{'='*80}")
    print(f"[OK] Demo complete! All data saved.")
    print(f"{'='*80}")

