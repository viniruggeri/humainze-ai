"""Humanize IA - Main application entry point."""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import admin, collect, predict
from app.api.java_predict import router as java_predict_router
from app.api.mobile_predictions import router as mobile_predictions_router
from app.core.config import get_settings
from app.core.logger import setup_logging
from app.core.otel import instrument_fastapi, setup_otel
from app.storage.db import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events."""
    # Startup
    settings = get_settings()

    # Initialize logging
    setup_logging()

    # Initialize OpenTelemetry
    setup_otel()

    # Initialize database
    init_db()

    yield

    # Shutdown
    pass


# Create FastAPI application
settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="AI-powered predictions, anomaly detection, and intelligent alerts",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Instrument with OpenTelemetry
instrument_fastapi(app)

# Include routers
app.include_router(collect.router, prefix=settings.api_prefix)
app.include_router(predict.router, prefix=settings.api_prefix)
app.include_router(admin.router, prefix=settings.api_prefix)

# Java integration endpoints (no prefix for direct access)
app.include_router(java_predict_router)

# Mobile endpoints (for mobile app consumption)
app.include_router(mobile_predictions_router, prefix=settings.api_prefix)


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "status": "operational",
        "endpoints": {
            "java_predict": "/predict",
            "data_collection": f"{settings.api_prefix}/collect",
            "predictions": f"{settings.api_prefix}/predict",
            "admin": f"{settings.api_prefix}/admin",
            "docs": "/docs",
            "health": "/health",
        },
    }


@app.get("/health")
async def health():
    """
    Health check endpoint for Java service.
    
    Returns:
        - status: Service health status
        - model_loaded: Whether models are loaded
        - last_prediction: Timestamp of last prediction (if available)
    """
    from app.storage.repository import ModelVersionRepository, get_session
    
    session = get_session()
    try:
        model_repo = ModelVersionRepository(session)
        active_models = model_repo.get_all_active()
        
        model_loaded = len(active_models) > 0
        
        # Get last prediction time (simplified)
        last_prediction = None
        if active_models:
            last_prediction = max([m.trained_at for m in active_models]).isoformat()
        
        return {
            "status": "healthy",
            "model_loaded": model_loaded,
            "active_models": len(active_models),
            "last_prediction": last_prediction
        }
    finally:
        session.close()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.debug,
        log_level="debug" if settings.debug else "info",
    )
