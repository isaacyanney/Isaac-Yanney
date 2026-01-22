"""
Pydantic schemas for API request/response models.
"""

from pydantic import BaseModel, Field
from typing import Dict, Optional


class PredictionResponse(BaseModel):
    """Response model for single prediction."""
    
    prediction: str = Field(..., description="Predicted defect class")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    class_probabilities: Dict[str, float] = Field(..., description="Probabilities for all classes")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    
    class Config:
        json_schema_extra = {
            "example": {
                "prediction": "Scratches",
                "confidence": 0.95,
                "class_probabilities": {
                    "Crazing": 0.01,
                    "Inclusion": 0.02,
                    "Patches": 0.01,
                    "Pitted_surface": 0.01,
                    "Rolled-in_scale": 0.00,
                    "Scratches": 0.95
                },
                "processing_time_ms": 45.2
            }
        }


class HealthResponse(BaseModel):
    """Response model for health check."""
    
    status: str = Field(..., description="API status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    device: str = Field(..., description="Device being used for inference")
    
    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "model_loaded": True,
                "device": "cuda"
            }
        }


class BatchPredictionItem(BaseModel):
    """Single item in batch prediction response."""
    
    filename: str
    prediction: Optional[str] = None
    confidence: Optional[float] = None
    probabilities: Optional[Dict[str, float]] = None
    error: Optional[str] = None


class BatchPredictionResponse(BaseModel):
    """Response model for batch prediction."""
    
    results: list[BatchPredictionItem]
    total_images: int
    successful: int
    processing_time_ms: float
