"""Data collection endpoints."""
import json
from datetime import datetime
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.core.logger import get_logger
from app.core.otel import get_tracer
from app.ml.fe import load_and_prepare_dataset as validate_data
from app.services.java_client import JavaClient
from app.storage.repository import DataPointRepository, get_session

logger = get_logger(__name__)
router = APIRouter(prefix="/collect", tags=["data-collection"])
tracer = get_tracer()


class DotNetData(BaseModel):
    """Schema for .NET service data."""

    metric_name: str = Field(..., description="Name of the metric")
    metric_value: float = Field(..., description="Metric value")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class IoTData(BaseModel):
    """Schema for IoT device data."""

    device_id: str = Field(..., description="IoT device identifier")
    team_id: str = Field(..., description="Team identifier associated with the device")
    metric_name: str = Field(..., description="Sensor metric name: temperatura, umidade, luminosidade")
    metric_value: float = Field(..., description="Sensor reading value")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class MobileData(BaseModel):
    """Schema for Mobile app data."""

    user_id: str = Field(..., description="User identifier")
    team_id: str = Field(..., description="Team identifier")
    metric_name: str = Field(..., description="Metric name: humor, carga_trabalho")
    metric_value: float = Field(..., description="Metric value")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = Field(default_factory=dict)


@router.post("/iot", status_code=status.HTTP_201_CREATED)
async def collect_iot_data(data: IoTData) -> Dict[str, Any]:
    """
    Collect data from IoT devices.
    """
    with tracer.start_as_current_span("collect_iot_data") as span:
        span.set_attribute("device_id", data.device_id)
        span.set_attribute("team_id", data.team_id)
        
        logger.info("collect_iot_start", device_id=data.device_id)
        
        session = get_session()
        try:
            data_repo = DataPointRepository(session)
            
            # Enrich metadata with device info
            metadata = data.metadata or {}
            metadata.update({"device_id": data.device_id})
            
            data_point = data_repo.create(
                source="iot",
                metric_name=data.metric_name,
                metric_value=data.metric_value,
                metadata=json.dumps(metadata),
                team_id=data.team_id # Store team_id for aggregation
            )
            
            return {"status": "success", "id": data_point.id}
        except Exception as e:
            logger.error("collect_iot_failed", error=str(e))
            raise HTTPException(status_code=500, detail=str(e))


@router.post("/mobile", status_code=status.HTTP_201_CREATED)
async def collect_mobile_data(data: MobileData) -> Dict[str, Any]:
    """
    Collect data from Mobile app.
    """
    with tracer.start_as_current_span("collect_mobile_data") as span:
        span.set_attribute("user_id", data.user_id)
        span.set_attribute("team_id", data.team_id)
        
        logger.info("collect_mobile_start", user_id=data.user_id)
        
        session = get_session()
        try:
            data_repo = DataPointRepository(session)
            
            # Enrich metadata with user info
            metadata = data.metadata or {}
            metadata.update({"user_id": data.user_id})
            
            data_point = data_repo.create(
                source="mobile",
                metric_name=data.metric_name,
                metric_value=data.metric_value,
                metadata=json.dumps(metadata),
                team_id=data.team_id # Store team_id for aggregation
            )
            
            return {"status": "success", "id": data_point.id}
        except Exception as e:
            logger.error("collect_mobile_failed", error=str(e))
            raise HTTPException(status_code=500, detail=str(e))





@router.post("/iot", status_code=status.HTTP_201_CREATED)
async def collect_iot_data(data: IoTData) -> Dict[str, Any]:
    """
    Collect data from IoT devices.

    Validates, preprocesses, and stores data in SQLite.
    Sends telemetry to Java via OTEL.
    """
    with tracer.start_as_current_span("collect_iot_data") as span:
        span.set_attribute("device_id", data.device_id)
        span.set_attribute("metric_name", data.metric_name)
        span.set_attribute("metric_value", data.metric_value)

        logger.info("collect_iot_start", device_id=data.device_id, metric_name=data.metric_name)

        try:
            # Add device_id to metadata
            metadata = data.metadata.copy()
            metadata["device_id"] = data.device_id

            # Validate data
            validated = validate_data(
                {
                    "source": "iot",
                    "metric_name": data.metric_name,
                    "metric_value": data.metric_value,
                    "timestamp": data.timestamp,
                    "metadata": metadata,
                }
            )

            # Store in database
            session = get_session()
            try:
                data_repo = DataPointRepository(session)
                data_point = data_repo.create(
                    source="iot",
                    metric_name=validated.metric_name,
                    metric_value=validated.metric_value,
                    metadata=json.dumps(metadata),
                )

                # Send to Java OTEL
                java_client = JavaClient()
                await java_client.send_logs(
                    [
                        {
                            "timestamp": data_point.timestamp.isoformat(),
                            "level": "INFO",
                            "message": f"Data collected from IoT device: {data.device_id}",
                            "attributes": {
                                "source": "iot",
                                "device_id": data.device_id,
                                "metric_name": data.metric_name,
                                "metric_value": data.metric_value,
                                "data_point_id": data_point.id,
                            },
                        }
                    ]
                )
                await java_client.close()

                logger.info("collect_iot_success", data_point_id=data_point.id)

                return {
                    "status": "success",
                    "data_point_id": data_point.id,
                    "source": "iot",
                    "device_id": data.device_id,
                    "metric_name": data.metric_name,
                    "timestamp": data_point.timestamp.isoformat(),
                }

            finally:
                session.close()

        except Exception as e:
            span.record_exception(e)
            logger.error("collect_iot_failed", error=str(e))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to collect data: {str(e)}",
            )
