"""
Rate limiting for API endpoints
"""

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from fastapi import Request
import os


def get_identifier(request: Request) -> str:
    """
    Get identifier for rate limiting
    Uses IP address by default, can be extended to use user ID from JWT
    """
    # Try to get user from request state (set by auth middleware)
    if hasattr(request.state, "user"):
        return request.state.user.get("username", get_remote_address(request))
    
    return get_remote_address(request)


# Create limiter instance
limiter = Limiter(
    key_func=get_identifier,
    default_limits=[
        os.getenv("RATE_LIMIT_DEFAULT", "100/minute"),  # Global default
        os.getenv("RATE_LIMIT_HOURLY", "1000/hour")
    ],
    storage_uri=os.getenv("RATE_LIMIT_STORAGE", "memory://"),  # Can use redis://localhost:6379
    strategy="fixed-window"
)


# Rate limit configurations for different endpoints
RATE_LIMITS = {
    "predict": "20/minute",      # Prediction is resource-intensive
    "scan_all": "5/minute",      # Very resource-intensive
    "analyze": "10/minute",      # Moderately resource-intensive
    "health": "100/minute",      # Light endpoint
    "token": "5/minute"          # Prevent brute force
}


def get_rate_limit(endpoint: str) -> str:
    """Get rate limit for specific endpoint"""
    return RATE_LIMITS.get(endpoint, "50/minute")

