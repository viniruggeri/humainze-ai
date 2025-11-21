"""Database models and connection management."""
from datetime import datetime
from typing import Optional

from sqlmodel import Column, DateTime, Field, SQLModel, create_engine
from sqlalchemy.sql import func

from app.core.config import get_settings


class DataPoint(SQLModel, table=True):
    """Collected data points from external sources."""

    __tablename__ = "data_points"

    id: Optional[int] = Field(default=None, primary_key=True)
    source: str = Field(index=True)  # "dotnet", "iot", "mobile"
    team_id: Optional[str] = Field(default=None, index=True) # Added for team aggregation
    timestamp: datetime = Field(
        sa_column=Column(DateTime(timezone=True), server_default=func.now())
    )
    metric_name: str = Field(index=True)
    metric_value: float
    extra_data: Optional[str] = Field(default=None, alias="metadata")  # JSON string - renamed from metadata (reserved)


class ModelVersion(SQLModel, table=True):
    """Model training versions and metadata."""

    __tablename__ = "model_versions"

    id: Optional[int] = Field(default=None, primary_key=True)
    model_type: str = Field(index=True)  # "prophet", "regression", "iforest"
    version: str = Field(index=True)
    trained_at: datetime = Field(
        sa_column=Column(DateTime(timezone=True), server_default=func.now())
    )
    model_hash: str
    metrics: Optional[str] = None  # JSON: MAE, RMSE, etc.
    drift_score: Optional[float] = None
    confidence_score: Optional[float] = None
    is_active: bool = Field(default=True)


class PredictionLog(SQLModel, table=True):
    """Prediction history and results."""

    __tablename__ = "prediction_logs"

    id: Optional[int] = Field(default=None, primary_key=True)
    model_version_id: int = Field(foreign_key="model_versions.id")
    prediction_type: str  # "prophet", "regression", "alert"
    timestamp: datetime = Field(
        sa_column=Column(DateTime(timezone=True), server_default=func.now())
    )
    input_data: str  # JSON
    prediction_result: str  # JSON
    confidence_score: Optional[float] = None
    execution_time_ms: Optional[float] = None


class DriftLog(SQLModel, table=True):
    """Drift detection history."""

    __tablename__ = "drift_logs"

    id: Optional[int] = Field(default=None, primary_key=True)
    model_version_id: int = Field(foreign_key="model_versions.id")
    timestamp: datetime = Field(
        sa_column=Column(DateTime(timezone=True), server_default=func.now())
    )
    drift_type: str  # "data", "model", "prediction"
    drift_score: float
    threshold: float
    triggered_retrain: bool = Field(default=False)
    details: Optional[str] = None  # JSON


class AlertLog(SQLModel, table=True):
    """Generated alerts history."""

    __tablename__ = "alert_logs"

    id: Optional[int] = Field(default=None, primary_key=True)
    timestamp: datetime = Field(
        sa_column=Column(DateTime(timezone=True), server_default=func.now())
    )
    severity: str  # "low", "medium", "high", "critical"
    message: str
    context: str  # JSON with predictions, drift, anomalies
    sent_to_java: bool = Field(default=False)
    java_response: Optional[str] = None


# Database engine
engine = None


def init_db() -> None:
    """Initialize database and create tables."""
    global engine
    settings = get_settings()
    engine = create_engine(
        settings.database_url,
        echo=settings.debug,
        connect_args={"check_same_thread": False} if "sqlite" in settings.database_url else {},
    )
    SQLModel.metadata.create_all(engine)


def get_engine():
    """Get database engine instance."""
    return engine
