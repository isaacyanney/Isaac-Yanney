# src/api/app.py

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Optional


import time
import uuid
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse
from PIL import Image

from ..training.inference import DefectPredictor, InferenceConfig


app = FastAPI(title="NEU Defect Detection API", version="0.1.0")

# Load once on startup (fast inference)
PREDICTOR: Optional[DefectPredictor] = None


@app.on_event("startup")
def _startup():
    global PREDICTOR
    cfg = InferenceConfig(
        checkpoint_path=Path("runs/neu_defect_baseline/best.pt"),
        model_name="resnet18",
        image_size=224,
    )
    PREDICTOR = DefectPredictor(cfg=cfg)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    top_k: int = Query(3, ge=1, le=6),
):
    global PREDICTOR
    if PREDICTOR is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    if file.content_type is None or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file")

    try:
        content = await file.read()
        img = Image.open(BytesIO(content))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the uploaded image")

    try:
        request_id = str(uuid.uuid4())
        t0 = time.perf_counter()
        result = PREDICTOR.predict(img, top_k=top_k)
        t1 = time.perf_counter()
        result["request_id"] = request_id
        result["inference_ms"] = round((t1 - t0) * 1000, 3)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")
