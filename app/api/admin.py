"""Admin endpoints for model management."""
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from app.core.logger import get_logger
from app.core.otel import get_tracer
from app.core.security import User, get_current_admin_user
from app.ml.training import train_and_evaluate_models as TrainingPipeline
from app.storage.repository import ModelVersionRepository, get_session

logger = get_logger(__name__)
router = APIRouter(prefix="/admin", tags=["admin"])
tracer = get_tracer()


class RetrainRequest(BaseModel):
    """Request schema for manual retraining."""

    model_type: str = Field(..., description="Model type: prophet, regression, iforest, or all")
    force: bool = Field(default=False, description="Force retrain even if cooldown is active")


@router.post("/retrain", dependencies=[Depends(get_current_admin_user)])
async def manual_retrain(
    request: RetrainRequest, current_user: User = Depends(get_current_admin_user)
) -> Dict[str, Any]:
    """
    Manually trigger model retraining.

    Requires admin privileges.
    """
    with tracer.start_as_current_span("admin_retrain") as span:
        span.set_attribute("model_type", request.model_type)
        span.set_attribute("force", request.force)
        span.set_attribute("user", current_user.username)

        logger.info(
            "admin_retrain_start",
            model_type=request.model_type,
            force=request.force,
            user=current_user.username,
        )

        try:
            pipeline = TrainingPipeline()
            session = get_session()

            try:
                if request.model_type == "all":
                    # Train all models
                    result = await pipeline.train_all_models(session)
                else:
                    # Train specific model
                    if request.model_type not in ["prophet", "regression", "iforest"]:
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail=f"Invalid model type: {request.model_type}",
                        )

                    result = await pipeline.execute_retrain(request.model_type)

                logger.info(
                    "admin_retrain_success",
                    model_type=request.model_type,
                    result=result,
                )

                return {
                    "status": "success",
                    "model_type": request.model_type,
                    "training_result": result,
                    "triggered_by": current_user.username,
                }

            finally:
                session.close()

        except HTTPException:
            raise
        except Exception as e:
            span.record_exception(e)
            logger.error("admin_retrain_failed", error=str(e))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Retraining failed: {str(e)}",
            )


@router.get("/status-models", dependencies=[Depends(get_current_admin_user)])
async def get_models_status(
    current_user: User = Depends(get_current_admin_user),
) -> Dict[str, Any]:
    """
    Get status of all active models.

    Requires admin privileges.
    Returns information about model versions, metrics, and training times.
    """
    with tracer.start_as_current_span("admin_status_models") as span:
        span.set_attribute("user", current_user.username)

        logger.info("admin_status_models", user=current_user.username)

        session = get_session()

        try:
            model_repo = ModelVersionRepository(session)
            active_models = model_repo.get_all_active()

            models_info = []
            for model in active_models:
                import json

                metrics = json.loads(model.metrics) if model.metrics else {}

                models_info.append(
                    {
                        "id": model.id,
                        "model_type": model.model_type,
                        "version": model.version,
                        "trained_at": model.trained_at.isoformat(),
                        "model_hash": model.model_hash,
                        "metrics": metrics,
                        "drift_score": model.drift_score,
                        "confidence_score": model.confidence_score,
                        "is_active": model.is_active,
                    }
                )

            logger.info("admin_status_models_success", models_count=len(models_info))

            return {
                "status": "success",
                "total_models": len(models_info),
                "models": models_info,
                "requested_by": current_user.username,
            }

        except Exception as e:
            span.record_exception(e)
            logger.error("admin_status_models_failed", error=str(e))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to get models status: {str(e)}",
            )
        finally:
            session.close()


@router.get("/health")
async def health_check() -> Dict[str, str]:
    """
    Health check endpoint.

    Returns service status.
    """
    return {"status": "healthy", "service": "humanize-ia"}
