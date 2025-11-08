"""
Generate secure JWT secret key and save to .env file
"""

import secrets
import os

def generate_secret_key():
    """Generate a secure random secret key"""
    return secrets.token_urlsafe(32)

def create_env_file():
    """Create .env file with JWT secret"""
    
    # Generate secret key
    secret_key = generate_secret_key()
    
    # Create .env content
    env_content = f"""# Stock Prediction API Configuration
# Generated on: {os.popen('date /t').read().strip()} {os.popen('time /t').read().strip()}

# JWT Authentication (KEEP THIS SECRET!)
JWT_SECRET_KEY={secret_key}

# API Configuration
API_HOST=0.0.0.0
API_PORT=5000
API_DEBUG=False

# Prediction Engine
PREDICTION_INTERVAL_MINUTES=5
DEFAULT_SYMBOLS=TECHM.NS

# Rate Limiting
RATE_LIMIT_PER_MINUTE=60
RATE_LIMIT_PER_HOUR=1000
"""
    
    # Check if .env already exists
    if os.path.exists('.env'):
        response = input(".env file already exists. Overwrite? (y/n): ").strip().lower()
        if response != 'y':
            print("Cancelled. Keeping existing .env file.")
            return
    
    # Write .env file
    with open('.env', 'w') as f:
        f.write(env_content)
    
    print("[OK] .env file created successfully!")
    print(f"\nJWT_SECRET_KEY: {secret_key[:20]}... (truncated)")
    print("\n[IMPORTANT]")
    print("   - Keep .env file secret (already in .gitignore)")
    print("   - Never commit .env to version control")
    print("   - Restart API server to use new secret")
    print("\n[Next steps]")
    print("   1. Restart API server: python api/server.py")
    print("   2. Re-import Postman collection (updated)")
    print("   3. Get new token from /auth/token endpoint")

if __name__ == "__main__":
    print("\n" + "="*60)
    print("JWT Secret Key Generator")
    print("="*60 + "\n")
    
    create_env_file()

