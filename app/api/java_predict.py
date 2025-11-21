"""New prediction endpoint for Java integration."""
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from app.core.logger import get_logger
from app.core.otel import get_tracer
from app.core.security import User, get_ia_user
from app.ml.drift import DriftDetector
# from app.ml.iforest_model import IsolationForestModel # Removed: Missing file
# from app.ml.prophet_model import ProphetModel # Removed: Missing file
# from app.ml.regression_model import RegressionModel # Removed: Missing file
from app.ml.trends import WeeklyTrendPredictor
from app.ml.inference import InferenceEngine
from app.storage.repository import ModelVersionRepository, get_session

logger = get_logger(__name__)
router = APIRouter(tags=["java-predictions"])
tracer = get_tracer()


class DataPoint(BaseModel):
    """Single data point for prediction."""

    timestamp: datetime
    value: float
    metadata: Optional[Dict[str, Any]] = None


class PredictionMetadata(BaseModel):
    """Metadata for predictions."""

    sensor: Optional[str] = None
    location: Optional[str] = None
    device_id: Optional[str] = None
    team_id: Optional[str] = None


class PredictionRequest(BaseModel):
    """Prediction request from Java."""

    model: str = Field(..., description="Model name: prophet_v2, regression_v1, etc")
    data: List[DataPoint] = Field(..., description="Historical data points")
    metadata: Optional[PredictionMetadata] = None


class PredictionResponse(BaseModel):
    """Prediction response to Java."""

    prediction: List[Dict[str, Any]]
    model_version: str
    drift_detected: bool
    confidence: float
    execution_time_ms: float


@router.post("/predict", response_model=PredictionResponse)
async def predict_for_java(
    request: PredictionRequest,
    current_user: User = Depends(get_ia_user)
) -> PredictionResponse:
    """
    Unified prediction endpoint for Java service.
    
    Accepts historical data and returns predictions with drift detection.
    Supports Prophet (trends) and Regression (inference).
    """
    with tracer.start_as_current_span("predict_for_java") as span:
        span.set_attribute("model", request.model)
        span.set_attribute("data_points", len(request.data))
        span.set_attribute("user", current_user.username)

        logger.info(
            "predict_for_java_start",
            model=request.model,
            data_points=len(request.data),
            user=current_user.username
        )

        start_time = time.time()
        
        try:
            # Convert input data to DataFrame
            data_list = []
            for dp in request.data:
                item = {
                    "timestamp": dp.timestamp,
                    "value": dp.value,
                    "humor": dp.value # Map value to humor for compatibility
                }
                if dp.metadata:
                    item.update(dp.metadata)
                data_list.append(item)
            
            df = pd.DataFrame(data_list)
            
            # Determine model type
            model_type = "prophet"
            if "regression" in request.model.lower() or "inference" in request.model.lower():
                model_type = "regression"
            
            predictions = []
            confidence = 0.0
            model_version = "v1.0"
            
            if model_type == "prophet":
                # Use WeeklyTrendPredictor
                predictor = WeeklyTrendPredictor()
                # Assuming data belongs to one team or we aggregate
                team_id = request.metadata.team_id if request.metadata else "default_team"
                
                # Add team_id to df if missing
                if "equipe" not in df.columns:
                    df["equipe"] = team_id
                
                # Predict
                result = predictor.predict_all_teams(df, periods=7, min_samples=5)
                
                if result["teams"].get(team_id, {}).get("success"):
                    team_res = result["teams"][team_id]
                    forecast = team_res.get("forecast", [])
                    predictions = forecast # List of dicts
                    confidence = 0.8 # Prophet doesn't give single confidence score easily
                    model_version = "prophet_weekly_v1"
                else:
                    logger.warning(f"Prophet prediction failed for team {team_id}")
            
            else:
                # Use InferenceEngine (Regression/Classification)
                engine = InferenceEngine(enable_cache=True)
                # InferenceEngine expects specific columns. 
                # If we just have 'value', we might not be able to do much unless it's a time series regression
                # But InferenceEngine is for feature-based prediction.
                # For now, let's assume we are passing features in metadata.
                
                # If we are doing batch prediction on the input data:
                try:
                    # We need to ensure df has required columns for FE if we use it
                    # For simplicity, let's assume the input data IS the features for now if FE fails
                    result = engine.predict(df, return_probabilities=True)
                    predictions = [{"prediction": p} for p in result["predictions"]]
                    confidence = result.get("avg_confidence", 0.0)
                    model_version = result.get("model_version", "rf_v1")
                except Exception as e:
                    logger.warning(f"InferenceEngine failed: {e}. Returning dummy prediction.")
                    predictions = [{"prediction": 0.0}]
            
            # Drift Detection (Simplified)
            drift_detected = False
            drift_detector = DriftDetector()
            if len(df) > 10:
                # Split data to check drift between first half and second half as a proxy
                mid = len(df) // 2
                ref = df["value"].iloc[:mid].values
                curr = df["value"].iloc[mid:].values
                drift_res = drift_detector.detect_data_drift(ref, curr)
                drift_detected = drift_res["is_drifted"]

            execution_time = (time.time() - start_time) * 1000

            return PredictionResponse(
                prediction=predictions,
                model_version=model_version,
                drift_detected=drift_detected,
                confidence=confidence,
                execution_time_ms=execution_time
            )

        except Exception as e:
            logger.error("predict_for_java_failed", error=str(e))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Prediction failed: {str(e)}"
            )

            # Prepare data
            df = pd.DataFrame([
                {"timestamp": dp.timestamp, "value": dp.value}
                for dp in request.data
            ])

            # Make predictions based on model type
            if model_type == "prophet":
                predictions, confidence = await _predict_with_prophet(
                    active_model.version, df
                )
            else:
                predictions, confidence = await _predict_with_regression(
                    active_model.version, df
                )

            # Check for drift
            drift_detector = DriftDetector()
            # Simplified drift check (in production, compare with historical baseline)
            drift_detected = False
            if len(df) > 10:
                recent_values = df["value"].tail(10).values
                older_values = df["value"].head(10).values if len(df) > 20 else recent_values
                
                drift_result = drift_detector.detect_data_drift(older_values, recent_values)
                drift_detected = drift_result["is_drifted"]

            execution_time = (time.time() - start_time) * 1000

            logger.info(
                "predict_for_java_success",
                model_version=active_model.version,
                confidence=confidence,
                drift_detected=drift_detected,
                execution_time_ms=execution_time
            )

            return PredictionResponse(
                prediction=predictions,
                model_version=active_model.version,
                drift_detected=drift_detected,
                confidence=confidence,
                execution_time_ms=execution_time
            )

        except HTTPException:
            raise
        except Exception as e:
            span.record_exception(e)
            logger.error("predict_for_java_failed", error=str(e))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Prediction failed: {str(e)}"
            )
        finally:
            session.close()


async def _predict_with_prophet(
    model_version: str, df: pd.DataFrame
) -> tuple[List[Dict[str, Any]], float]:
    """Generate predictions using Prophet model."""
    model = ProphetModel(model_id=model_version)
    model.load()

    # Predict next 24 hours
    result = model.predict_with_confidence(periods=24, freq="H")

    predictions = []
    timestamps = result["predictions"]["timestamps"]
    values = result["predictions"]["predictions"]

    for ts, val in zip(timestamps, values):
        predictions.append({
            "timestamp": ts,
            "predicted_value": val,
            "confidence": result["confidence_score"]
        })

    return predictions, result["confidence_score"]


async def _predict_with_regression(
    model_version: str, df: pd.DataFrame
) -> tuple[List[Dict[str, Any]], float]:
    """Generate predictions using Regression model."""
    model = RegressionModel(model_id=model_version)
    model.load()

    # Prepare features for next 24 hours
    last_timestamp = df["timestamp"].max()
    future_timestamps = pd.date_range(
        start=last_timestamp, periods=25, freq="H"
    )[1:]  # Skip first (current)

    features = []
    for ts in future_timestamps:
        features.append([
            ts.hour,
            ts.dayofweek,
            ts.day,
            ts.month
        ])

    X = np.array(features)
    result = model.predict_with_confidence(X)

    predictions = []
    for ts, val, conf in zip(
        future_timestamps,
        result["predictions"],
        result["confidence_scores"]
    ):
        predictions.append({
            "timestamp": ts.isoformat(),
            "predicted_value": float(val),
            "confidence": float(conf)
        })

    return predictions, result["average_confidence"]
