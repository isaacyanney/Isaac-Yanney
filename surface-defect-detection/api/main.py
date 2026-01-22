"""
FastAPI application for surface defect detection inference.
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import torch
import io
import time
from typing import Dict, Any
import numpy as np

from .inference import DefectDetector
from .schemas import PredictionResponse, HealthResponse

# Initialize FastAPI app
app = FastAPI(
    title="Surface Defect Detection API",
    description="API for detecting surface defects in industrial images",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize detector (will be loaded on startup)
detector = None


@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    global detector
    try:
        model_path = "models/best_model.pth"
        detector = DefectDetector(model_path=model_path)
        print(f"Model loaded from {model_path}")
    except Exception as e:
        print(f"Warning: Could not load model: {e}")
        print("API will start but predictions will fail until model is available.")


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint."""
    return {
        "message": "Surface Defect Detection API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    model_loaded = detector is not None
    
    return HealthResponse(
        status="healthy" if model_loaded else "unhealthy",
        model_loaded=model_loaded,
        device=str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "cpu"
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    """
    Predict defect class from uploaded image.
    
    Args:
        file: Image file to analyze
    
    Returns:
        Prediction results including class, confidence, and processing time
    """
    if detector is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please check server logs."
        )
    
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="File must be an image"
        )
    
    try:
        # Read image
        start_time = time.time()
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        
        # Make prediction
        result = detector.predict(image)
        processing_time = (time.time() - start_time) * 1000  # Convert to ms
        
        # Prepare response
        response = PredictionResponse(
            prediction=result['class_name'],
            confidence=float(result['confidence']),
            class_probabilities=result['probabilities'],
            processing_time_ms=processing_time
        )
        
        return response
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/predict_batch")
async def predict_batch(files: list[UploadFile] = File(...)):
    """
    Predict defects for multiple images.
    
    Args:
        files: List of image files
    
    Returns:
        List of predictions for each image
    """
    if detector is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )
    
    if len(files) > 10:
        raise HTTPException(
            status_code=400,
            detail="Maximum 10 images per batch"
        )
    
    results = []
    start_time = time.time()
    
    for file in files:
        if not file.content_type.startswith("image/"):
            continue
        
        try:
            contents = await file.read()
            image = Image.open(io.BytesIO(contents)).convert('RGB')
            result = detector.predict(image)
            results.append({
                "filename": file.filename,
                "prediction": result['class_name'],
                "confidence": float(result['confidence']),
                "probabilities": result['probabilities']
            })
        except Exception as e:
            results.append({
                "filename": file.filename,
                "error": str(e)
            })
    
    processing_time = (time.time() - start_time) * 1000
    
    return {
        "results": results,
        "total_images": len(files),
        "successful": len([r for r in results if "error" not in r]),
        "processing_time_ms": processing_time
    }


@app.get("/classes")
async def get_classes():
    """Get list of defect classes the model can detect."""
    if detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "classes": detector.class_names,
        "num_classes": len(detector.class_names)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
