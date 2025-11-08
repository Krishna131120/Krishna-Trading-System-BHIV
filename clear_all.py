"""
Clear all data, models, logs, and cache
Use this before training new symbols to start fresh
"""

import shutil
from pathlib import Path
from datetime import datetime, timedelta
import sys

def clear_all():
    """Clear everything for fresh start"""
    
    print("\n" + "="*60)
    print("CLEARING ALL DATA")
    print("="*60 + "\n")
    
    items_to_clear = [
        ("Cache", "data/cache"),
        ("Features", "data/features"),
        ("Models", "models"),
        ("Logs", "logs"),
        ("Training Manifest", "logs/trained_symbols.json")
    ]
    
    for name, path in items_to_clear:
        p = Path(path)
        
        if path.endswith('.json') and p.exists():
            # Delete specific file
            p.unlink()
            print(f"[OK] Deleted: {name}")
        elif p.exists() and p.is_dir():
            # Clear directory contents
            count = 0
            for item in p.iterdir():
                if item.is_file():
                    item.unlink()
                    count += 1
                elif item.is_dir() and item.name == '__pycache__':
                    shutil.rmtree(item)
            
            if count > 0:
                print(f"[OK] Cleared {name}: {count} files removed")
            else:
                print(f"[-] {name}: Already empty")
        else:
            print(f"[-] {name}: Not found")
    
    print("\n" + "="*60)
    print("ALL CLEARED! Ready for fresh training.")
    print("="*60)
    print("\nNext steps:")
    print("  1. python run_interactive.py")
    print("  2. Choose option 1: Train models")
    print("  3. Enter your symbols")
    print("  4. python api/server.py (or use curl)")
    print("="*60 + "\n")

def clean_expired_models(days: int = 30):
    """Delete models older than specified days"""
    
    print("\n" + "="*60)
    print(f"CLEANING EXPIRED MODELS (older than {days} days)")
    print("="*60 + "\n")
    
    models_dir = Path("models")
    if not models_dir.exists():
        print("No models folder found.")
        return
    
    cutoff_date = datetime.now() - timedelta(days=days)
    deleted_count = 0
    
    # Group files by symbol
    symbols_checked = set()
    
    for file in models_dir.glob("lightgbm_*.pkl"):
        if file.stem.endswith("_scaler"):
            continue
        
        symbol = file.stem.replace("lightgbm_", "")
        if symbol in symbols_checked:
            continue
        
        symbols_checked.add(symbol)
        
        # Check age
        model_time = datetime.fromtimestamp(file.stat().st_mtime)
        age_days = (datetime.now() - model_time).days
        
        if model_time < cutoff_date:
            print(f"[OK] Deleting {symbol} models ({age_days} days old)...")
            
            # Delete all files for this symbol
            patterns = [
                f"lightgbm_{symbol}*.pkl",
                f"xgboost_{symbol}*.pkl",
                f"xgboost_{symbol}*.json",
                f"dqn_{symbol}*.pkl"
            ]
            
            for pattern in patterns:
                for f in models_dir.glob(pattern):
                    f.unlink()
                    deleted_count += 1
        else:
            print(f"[-] Keeping {symbol} ({age_days} days old)")
    
    print(f"\n[OK] Deleted {deleted_count} files")
    print("="*60 + "\n")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--expired":
        days = int(sys.argv[2]) if len(sys.argv) > 2 else 30
        clean_expired_models(days)
    else:
        clear_all()


