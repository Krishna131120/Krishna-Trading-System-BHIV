"""
Pydantic models for API request/response validation
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, validator
from datetime import datetime


class PredictRequest(BaseModel):
    """Request model for /tools/predict endpoint"""
    symbols: List[str] = Field(..., min_items=1, max_items=10, description="Stock symbols to predict")
    horizon: str = Field(default="intraday", description="Prediction horizon: intraday, daily, weekly")
    risk_profile: str = Field(default="moderate", description="Risk profile: conservative, moderate, aggressive")
    
    @validator('symbols')
    def validate_symbols(cls, v):
        """Validate stock symbols"""
        if not v:
            raise ValueError("At least one symbol required")
        # Clean and uppercase symbols
        return [s.strip().upper() for s in v]
    
    @validator('horizon')
    def validate_horizon(cls, v):
        """Validate horizon"""
        valid_horizons = ['intraday', 'daily', 'weekly']
        if v.lower() not in valid_horizons:
            raise ValueError(f"Horizon must be one of: {valid_horizons}")
        return v.lower()
    
    @validator('risk_profile')
    def validate_risk_profile(cls, v):
        """Validate risk profile"""
        valid_profiles = ['conservative', 'moderate', 'aggressive']
        if v.lower() not in valid_profiles:
            raise ValueError(f"Risk profile must be one of: {valid_profiles}")
        return v.lower()


class ScanAllRequest(BaseModel):
    """Request model for /tools/scan_all endpoint"""
    universe: Optional[List[str]] = Field(default=None, description="Custom universe of symbols to scan")
    min_confidence: float = Field(default=0.5, ge=0, le=1, description="Minimum confidence threshold")
    top_n: int = Field(default=10, ge=1, le=100, description="Number of top predictions to return")


class AnalyzeRequest(BaseModel):
    """Request model for /tools/analyze endpoint"""
    symbols: List[str] = Field(..., min_items=1, max_items=5, description="Symbols to analyze in detail")
    include_features: bool = Field(default=True, description="Include feature analysis")
    include_explanation: bool = Field(default=True, description="Include prediction explanation")
    
    @validator('symbols')
    def validate_symbols(cls, v):
        """Validate and clean symbols"""
        return [s.strip().upper() for s in v]


class PredictionResponse(BaseModel):
    """Response model for individual prediction"""
    symbol: str
    timestamp: str
    current_price: float
    predicted_price: float
    predicted_return: float
    action: str
    confidence: float
    score: float
    reason: str
    model_version: str
    individual_predictions: Dict[str, Any]
    ensemble_details: Optional[Dict[str, Any]] = None
    warning: Optional[str] = None


class PredictResponse(BaseModel):
    """Response model for /tools/predict endpoint"""
    request_id: str
    timestamp: str
    predictions: List[PredictionResponse]
    summary: Dict[str, Any]


class ScanAllResponse(BaseModel):
    """Response model for /tools/scan_all endpoint"""
    request_id: str
    timestamp: str
    total_scanned: int
    shortlist: List[PredictionResponse]
    summary: Dict[str, Any]


class AnalysisResponse(BaseModel):
    """Response model for /tools/analyze endpoint"""
    request_id: str
    timestamp: str
    analyses: List[Dict[str, Any]]


class HealthResponse(BaseModel):
    """Response model for /tools/health endpoint"""
    status: str
    timestamp: str
    uptime_seconds: float
    models_loaded: Dict[str, int]
    cache_stats: Dict[str, Any]
    system_resources: Dict[str, Any]


class TokenRequest(BaseModel):
    """Request model for authentication"""
    username: str = Field(..., min_length=3, max_length=50)
    password: str = Field(..., min_length=8)


class TokenResponse(BaseModel):
    """Response model for authentication"""
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class MCPToolRequest(BaseModel):
    """MCP-style tool invocation request"""
    tool: str = Field(..., description="Tool name: predict, scan_all, analyze, health")
    parameters: Dict[str, Any] = Field(..., description="Tool-specific parameters")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Optional metadata")


class MCPToolResponse(BaseModel):
    """MCP-style tool invocation response"""
    tool: str
    status: str
    result: Any
    metadata: Dict[str, Any]
    timestamp: str

