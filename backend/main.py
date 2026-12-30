import os
import sys
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

# Ensure root directory is on Python path so backend can be imported easily
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.config import (
    ALLOWED_ORIGINS,
    CLASS_NAMES,
    GROQ_MODEL,
    MODEL_NAME,
    MODEL_PATH,
)
from backend.groq_service import groq_summary_service
from backend.model_service import model_service
from backend.schemas import (
    HealthResponse,
    MedicalSummary,
    PredictionResponse,
    SummarizeRequest,
)

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/jpg", "application/octet-stream"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load the trained DenseNet121 model and initialize Grad-CAM
    try:
        model_service.load_model()
    except Exception as e:
        print(f"Warning: Failed to load model during startup: {e}")
    yield


app = FastAPI(
    title="DignostX - Explainable Medical Diagnostic API (DenseNet121)",
    description=(
        "DignostX is an AI-powered medical imaging system designed to assist in "
        "preliminary analysis of medical scans. It classifies images into glioma, "
        "notumor, and pituitary using DenseNet121, provides Explainable AI (XAI) Grad-CAM "
        "heatmaps, and delivers clinical summaries via Groq LLM."
    ),
    version="2.1.0",
    lifespan=lifespan,
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["General"])
async def root():
    return {
        "title": "DignostX",
        "description": "Explainable Medical Diagnostic System with Grad-CAM and Groq AI",
        "model": MODEL_NAME,
        "model_path": MODEL_PATH,
        "classes": CLASS_NAMES,
        "features": {
            "explainable_ai": "Grad-CAM Heatmap Visualization",
            "clinical_synthesis": "Groq LLM Clinical Reasoning",
        },
        "endpoints": {
            "health": "/health",
            "predict": "/predict (POST multipart/form-data with file)",
            "summarize": "/summarize (POST JSON to generate summary on predictions)",
            "docs": "/docs",
        },
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Checks service health, model loading status, and Grad-CAM/Groq readiness."""
    return HealthResponse(
        status="ok" if model_service.is_loaded() else "degraded",
        model_loaded=model_service.is_loaded(),
        model_name=MODEL_NAME,
        model_path=MODEL_PATH,
        classes=CLASS_NAMES,
        groq_configured=groq_summary_service.is_configured(),
        groq_model=GROQ_MODEL,
        gradcam_supported=model_service.grad_model is not None,
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Prediction"],
)
async def predict_image(
    file: UploadFile = File(..., description="Medical image file (JPG or PNG)"),
    include_heatmap: bool = Query(
        True,
        description="Whether to generate Grad-CAM explainable AI heatmap"
    ),
    include_summary: bool = Query(
        True,
        description="Whether to generate an AI clinical summary via Groq"
    ),
):
    """Uploads a medical scan image (e.g. brain MRI / radiograph), performs DenseNet121 classification,
    generates an Explainable AI (Grad-CAM) heatmap, and produces a Groq AI clinical summary.
    """
    filename = file.filename or "uploaded_image.jpg"
    ext = os.path.splitext(filename)[1].lower()

    if ext not in [".jpg", ".jpeg", ".png"] and file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file type '{ext or file.content_type}'. Please upload a JPG or PNG image.",
        )

    try:
        image_bytes = await file.read()
        if len(image_bytes) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty.",
            )

        # 1. Vision Model Inference & Grad-CAM Heatmap
        prediction = model_service.predict(
            image_bytes=image_bytes,
            filename=filename,
            include_heatmap=include_heatmap,
        )

        # 2. Groq AI Summary Generation (if requested)
        if include_summary:
            summary = await groq_summary_service.generate_summary(
                predicted_class=prediction.predicted_class,
                confidence=prediction.confidence,
                probabilities=prediction.probabilities,
            )
            prediction.summary = summary

        return prediction

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {str(e)}",
        )


@app.post(
    "/summarize",
    response_model=MedicalSummary,
    status_code=status.HTTP_200_OK,
    tags=["Summarization"],
)
async def summarize_prediction(request: SummarizeRequest):
    """Generates an intelligent clinical report summary for given model predictions using Groq AI."""
    summary = await groq_summary_service.generate_summary(
        predicted_class=request.predicted_class,
        confidence=request.confidence,
        probabilities=request.probabilities,
        patient_notes=request.patient_notes,
    )
    return summary
