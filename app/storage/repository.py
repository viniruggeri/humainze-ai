"""Repository pattern for database operations."""
from datetime import datetime, timedelta
from typing import Any, Optional

from sqlmodel import Session, select, desc

from app.storage.db import (
    AlertLog,
    DataPoint,
    DriftLog,
    ModelVersion,
    PredictionLog,
    get_engine,
)


class DataPointRepository:
    """Repository for data point operations."""

    def __init__(self, session: Session):
        self.session = session

    def create(
        self, 
        source: str, 
        metric_name: str, 
        metric_value: float, 
        metadata: Optional[str] = None,
        team_id: Optional[str] = None
    ) -> DataPoint:
        """Create new data point."""
        data_point = DataPoint(
            source=source,
            metric_name=metric_name,
            metric_value=metric_value,
            metadata=metadata,
            team_id=team_id
        )
        self.session.add(data_point)
        self.session.commit()
        self.session.refresh(data_point)
        return data_point

    def get_recent(
        self, source: Optional[str] = None, hours: int = 168, limit: int = 10000
    ) -> list[DataPoint]:
        """Get recent data points."""
        query = select(DataPoint).where(
            DataPoint.timestamp >= datetime.utcnow() - timedelta(hours=hours)
        )
        if source:
            query = query.where(DataPoint.source == source)
        query = query.order_by(desc(DataPoint.timestamp)).limit(limit)
        return list(self.session.exec(query).all())


class ModelVersionRepository:
    """Repository for model version operations."""

    def __init__(self, session: Session):
        self.session = session

    def create(
        self,
        model_type: str,
        version: str,
        model_hash: str,
        metrics: Optional[str] = None,
        drift_score: Optional[float] = None,
        confidence_score: Optional[float] = None,
    ) -> ModelVersion:
        """Create new model version."""
        # Deactivate previous versions
        previous = self.session.exec(
            select(ModelVersion).where(
                ModelVersion.model_type == model_type, ModelVersion.is_active == True
            )
        ).all()
        for model in previous:
            model.is_active = False
            self.session.add(model)

        # Create new version
        model_version = ModelVersion(
            model_type=model_type,
            version=version,
            model_hash=model_hash,
            metrics=metrics,
            drift_score=drift_score,
            confidence_score=confidence_score,
            is_active=True,
        )
        self.session.add(model_version)
        self.session.commit()
        self.session.refresh(model_version)
        return model_version

    def get_active(self, model_type: str) -> Optional[ModelVersion]:
        """Get active model version for type."""
        return self.session.exec(
            select(ModelVersion).where(
                ModelVersion.model_type == model_type, ModelVersion.is_active == True
            )
        ).first()

    def get_all_active(self) -> list[ModelVersion]:
        """Get all active model versions."""
        return list(
            self.session.exec(select(ModelVersion).where(ModelVersion.is_active == True)).all()
        )

    def get_last_train_time(self, model_type: str) -> Optional[datetime]:
        """Get last training time for model type."""
        model = self.session.exec(
            select(ModelVersion)
            .where(ModelVersion.model_type == model_type)
            .order_by(desc(ModelVersion.trained_at))
        ).first()
        return model.trained_at if model else None


class PredictionLogRepository:
    """Repository for prediction log operations."""

    def __init__(self, session: Session):
        self.session = session

    def create(
        self,
        model_version_id: int,
        prediction_type: str,
        input_data: str,
        prediction_result: str,
        confidence_score: Optional[float] = None,
        execution_time_ms: Optional[float] = None,
    ) -> PredictionLog:
        """Create prediction log entry."""
        log = PredictionLog(
            model_version_id=model_version_id,
            prediction_type=prediction_type,
            input_data=input_data,
            prediction_result=prediction_result,
            confidence_score=confidence_score,
            execution_time_ms=execution_time_ms,
        )
        self.session.add(log)
        self.session.commit()
        self.session.refresh(log)
        return log


class DriftLogRepository:
    """Repository for drift log operations."""

    def __init__(self, session: Session):
        self.session = session

    def create(
        self,
        model_version_id: int,
        drift_type: str,
        drift_score: float,
        threshold: float,
        triggered_retrain: bool = False,
        details: Optional[str] = None,
    ) -> DriftLog:
        """Create drift log entry."""
        log = DriftLog(
            model_version_id=model_version_id,
            drift_type=drift_type,
            drift_score=drift_score,
            threshold=threshold,
            triggered_retrain=triggered_retrain,
            details=details,
        )
        self.session.add(log)
        self.session.commit()
        self.session.refresh(log)
        return log


class AlertLogRepository:
    """Repository for alert log operations."""

    def __init__(self, session: Session):
        self.session = session

    def create(
        self,
        severity: str,
        message: str,
        context: str,
        sent_to_java: bool = False,
        java_response: Optional[str] = None,
    ) -> AlertLog:
        """Create alert log entry."""
        log = AlertLog(
            severity=severity,
            message=message,
            context=context,
            sent_to_java=sent_to_java,
            java_response=java_response,
        )
        self.session.add(log)
        self.session.commit()
        self.session.refresh(log)
        return log


def get_session() -> Session:
    """Get database session."""
    return Session(get_engine())
