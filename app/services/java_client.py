"""Client for Java service communication (OTEL and alerts)."""
import time
from typing import Any, Dict, List, Optional

from app.core.config import get_settings
from app.core.logger import get_logger
from app.services.base_client import BaseHTTPClient

logger = get_logger(__name__)


class JavaClient(BaseHTTPClient):
    """HTTP client for Java service (OTEL collector and alerts)."""

    def __init__(self, ia_token: Optional[str] = None):
        settings = get_settings()
        super().__init__(base_url=settings.java_base_url)
        self.ia_token = ia_token or settings.ia_token
        self.default_headers = {"Authorization": f"Bearer {self.ia_token}"}

    async def send_traces(self, spans: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Send traces to Java backend using OtelIngestRequest format."""
        try:
            from datetime import datetime, timezone
            import json
            
            settings = get_settings()
            current_time = datetime.now(timezone.utc).isoformat()
            
            # Transformar para SpanIngestRequest
            # fields: traceId, spanId, parentSpanId, timestamp, durationMs, originModule, name, attributes
            mapped_spans = []
            for span in spans:
                # Extrair campos conhecidos
                known_fields = ["traceId", "spanId", "parentSpanId", "timestamp", "duration_ms", "operation", "name"]
                attributes = {k: v for k, v in span.items() if k not in known_fields}
                
                mapped_spans.append({
                    "traceId": span.get("traceId"),
                    "spanId": span.get("spanId"),
                    "parentSpanId": span.get("parentSpanId"),
                    "timestamp": span.get("timestamp", current_time),
                    "durationMs": span.get("duration_ms"),
                    "originModule": "IA",  # ModuleType
                    "name": span.get("operation") or span.get("name"),
                    "attributes": attributes
                })
            
            # OtelIngestRequest: {teamTag, timestamp, payloadJson}
            payload = {
                "teamTag": settings.ia_team_tag,
                "timestamp": current_time,
                "payloadJson": json.dumps(mapped_spans)
            }
            
            response = await self.post(
                "/otel/v1/traces",
                json=payload,
                headers=self.default_headers
            )
            logger.info("send_traces_success", spans_count=len(spans))
            return {"status": "accepted", "spans_sent": len(spans)}
        except Exception as e:
            logger.error("send_traces_failed", error=str(e))
            return {}

    async def send_metrics(self, metrics: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Send metrics to Java backend using OtelIngestRequest format."""
        try:
            from datetime import datetime, timezone
            import json
            
            settings = get_settings()
            current_time = datetime.now(timezone.utc).isoformat()
            
            # Transformar para MetricIngestRequest
            # fields: key, value, timestamp, originModule, metadata
            mapped_metrics = []
            for metric in metrics:
                # Extrair campos conhecidos
                known_fields = ["metric", "key", "value", "timestamp"]
                metadata = {k: v for k, v in metric.items() if k not in known_fields}
                
                mapped_metrics.append({
                    "key": metric.get("metric") or metric.get("key"),
                    "value": float(metric.get("value", 0.0)),
                    "timestamp": metric.get("timestamp", current_time),
                    "originModule": "IA",  # ModuleType
                    "metadata": metadata
                })
            
            # OtelIngestRequest: {teamTag, timestamp, payloadJson}
            payload = {
                "teamTag": settings.ia_team_tag,
                "timestamp": current_time,
                "payloadJson": json.dumps(mapped_metrics)
            }
            
            response = await self.post(
                "/otel/v1/metrics",
                json=payload,
                headers=self.default_headers
            )
            logger.info("send_metrics_success", metrics_count=len(metrics))
            return {"status": "accepted", "metrics_sent": len(metrics)}
        except Exception as e:
            logger.error("send_metrics_failed", error=str(e))
            return {}

    async def send_logs(self, logs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Send logs to Java backend using OtelIngestRequest format."""
        try:
            from datetime import datetime, timezone
            import json
            
            settings = get_settings()
            current_time = datetime.now(timezone.utc).isoformat()
            
            # Transformar para LogIngestRequest
            # fields: originModule, timestamp, level, message, traceId, spanId, attributes
            mapped_logs = []
            for log_item in logs:
                known_fields = ["level", "message", "traceId", "spanId", "timestamp"]
                attributes = {k: v for k, v in log_item.items() if k not in known_fields}
                
                mapped_logs.append({
                    "originModule": "IA",  # ModuleType
                    "timestamp": log_item.get("timestamp", current_time),
                    "level": log_item.get("level", "INFO"),
                    "message": log_item.get("message", ""),
                    "traceId": log_item.get("traceId"),
                    "spanId": log_item.get("spanId"),
                    "attributes": attributes
                })
            
            # OtelIngestRequest: {teamTag, timestamp, payloadJson}
            payload = {
                "teamTag": settings.ia_team_tag,
                "timestamp": current_time,
                "payloadJson": json.dumps(mapped_logs)
            }
            
            response = await self.post(
                "/otel/v1/logs",
                json=payload,
                headers=self.default_headers
            )
            logger.info("send_logs_success", logs_count=len(logs))
            return {"status": "accepted", "logs_sent": len(logs)}
        except Exception as e:
            logger.error("send_logs_failed", error=str(e))
            return {}

    async def create_alert(
        self, team_tag: str, alert_type: str, message: str
    ) -> Dict[str, Any]:
        """
        Create alert in Java system using AlertRequest.
        
        Args:
            team_tag: Team identifier (e.g., "IA")
            alert_type: Alert type - must be one of: SERVICE_DOWN, DRIFT, MODEL_ERROR
            message: Alert message
        """
        try:
            # Validar tipo de alerta (AlertType enum)
            valid_types = ["SERVICE_DOWN", "DRIFT", "MODEL_ERROR"]
            if alert_type not in valid_types:
                logger.warning("invalid_alert_type", type=alert_type, using_default="MODEL_ERROR")
                alert_type = "MODEL_ERROR"
            
            # AlertRequest: {teamTag, type, message}
            payload = {
                "teamTag": team_tag,
                "type": alert_type,
                "message": message
            }
            
            response = await self.post(
                "/alerts",
                json=payload,
                headers=self.default_headers
            )
            
            result = response.json()
            logger.info("create_alert_success", alert_type=alert_type, alert_id=result.get("id"))
            return result
            
        except Exception as e:
            logger.error("create_alert_failed", error=str(e), alert_type=alert_type)
            raise

    async def get_alert(self, alert_id: int) -> Dict[str, Any]:
        """Get alert by ID."""
        response = await self.get(
            f"/alerts/{alert_id}",
            headers=self.default_headers
        )
        return response.json()

    async def list_alerts(self) -> List[Dict[str, Any]]:
        """List all alerts."""
        response = await self.get(
            "/alerts",
            headers=self.default_headers
        )
        return response.json()

    async def resolve_alert(self, alert_id: int) -> Dict[str, Any]:
        """Resolve an alert."""
        response = await self.client.put(
            f"/alerts/{alert_id}/resolve",
            headers=self.default_headers
        )
        return response.json()

    async def health_check(self) -> bool:
        """Check Java service health."""
        try:
            response = await self.get("/actuator/health")
            return response.status_code == 200
        except Exception:
            return False

    async def _fallback_save(self, data_type: str, data: List[Dict[str, Any]]) -> None:
        """Save data to SQLite as fallback when Java is unreachable."""
        import json
        from datetime import datetime, timezone
        from app.storage.repository import get_session
        from app.storage.db import DataPoint
        
        try:
            session = get_session()
            for item in data:
                data_point = DataPoint(
                    timestamp=datetime.now(timezone.utc),
                    source="fallback",
                    metric_name=f"otel_{data_type}",
                    metric_value=0.0,
                    metadata=json.dumps(item)
                )
                session.add(data_point)
            session.commit()
            session.close()
            logger.info("fallback_save_success", data_type=data_type, count=len(data))
        except Exception as e:
            logger.error("fallback_save_failed", error=str(e))

def get_java_client() -> JavaClient:
    """Get Java client instance."""
    return JavaClient()
