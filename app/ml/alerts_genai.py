"""Generative AI alerts using OpenAI API and automatic alert triggers."""
import json
from typing import Any, Dict, Optional

from openai import AsyncOpenAI

from app.core.config import get_settings
from app.core.logger import get_logger
from app.services.java_client import JavaClient

logger = get_logger(__name__)


class AlertType:
    """
    Alert types for Java integration.
    Mapped to valid Java backend types: DRIFT, MODEL_ERROR, SERVICE_DOWN.
    """
    DRIFT = "DRIFT"
    ANOMALY = "MODEL_ERROR"
    FAILURE = "SERVICE_DOWN"
    LOW_CONFIDENCE = "MODEL_ERROR"
    RETRAIN = "MODEL_ERROR"
    COMMUNICATION_ERROR = "SERVICE_DOWN"


class AlertGenerator:
    """Generate intelligent alerts using OpenAI and send to Java."""

    def __init__(self):
        settings = get_settings()
        self.client = AsyncOpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_model
        self.max_tokens = settings.openai_max_tokens
        self.temperature = settings.openai_temperature
        self.java_client = JavaClient()

    async def generate_and_send_alert(
        self,
        predictions: Dict[str, Any],
        drift_info: Dict[str, Any],
        anomalies: Dict[str, Any],
        context: Dict[str, Any],
        team_tag: str = "IA"
    ) -> Dict[str, Any]:
        """Generate intelligent alert and send to Java system."""
        logger.info("alert_generation_start", context=context.get("source", "unknown"))

        # Generate alert using AI
        alert_result = await self.generate_alert(predictions, drift_info, anomalies, context)

        if not alert_result["success"]:
            logger.warning("alert_generation_failed_using_fallback")

        alert_data = alert_result["alert"]

        # Determine alert type for Java
        java_alert_type = self._determine_alert_type(drift_info, anomalies, alert_data)

        # Build message for Java
        java_message = self._build_java_message(alert_data, predictions, drift_info, anomalies)

        # Send to Java
        try:
            java_response = await self.java_client.create_alert(
                team_tag=team_tag,
                alert_type=java_alert_type,
                message=java_message
            )
            
            logger.info("alert_sent_to_java", alert_id=java_response.get("id"), type=java_alert_type)
            
            return {
                "success": True,
                "alert": alert_data,
                "java_alert_id": java_response.get("id"),
                "java_response": java_response
            }
            
        except Exception as e:
            logger.error("failed_to_send_alert_to_java", error=str(e))
            return {
                "success": False,
                "alert": alert_data,
                "error": f"Failed to send to Java: {str(e)}"
            }

    async def generate_alert(
        self,
        predictions: Dict[str, Any],
        drift_info: Dict[str, Any],
        anomalies: Dict[str, Any],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Generate intelligent alert based on ML insights."""
        # Build context prompt
        context_text = self._build_context(predictions, drift_info, anomalies, context)

        # System prompt
        system_prompt = """You are an AI monitoring assistant for the Humanize system.
Your role is to analyze machine learning predictions, drift detection, and anomalies,
then generate concise, actionable alerts with appropriate severity levels.

Respond ONLY with valid JSON in this format:
{
    "severity": "low|medium|high|critical",
    "message": "Clear, concise alert message",
    "recommendations": ["action 1", "action 2"],
    "affected_metrics": ["metric1", "metric2"]
}

Severity guidelines:
- low: Minor deviations, informational
- medium: Notable changes requiring attention
- high: Significant issues affecting performance
- critical: Immediate action required, system at risk
"""

        try:
            # Call OpenAI API
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": context_text},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                response_format={"type": "json_object"},
            )

            # Parse response
            alert_data = json.loads(response.choices[0].message.content)

            logger.info(
                "alert_generation_complete",
                severity=alert_data.get("severity", "unknown"),
                tokens_used=response.usage.total_tokens,
            )

            return {
                "success": True,
                "alert": alert_data,
                "tokens_used": response.usage.total_tokens,
                "model": self.model,
            }

        except Exception as e:
            logger.error("alert_generation_failed", error=str(e))
            # Fallback alert
            return {
                "success": False,
                "alert": {
                    "severity": "medium",
                    "message": "Alert generation failed, manual review recommended",
                    "recommendations": ["Review system logs", "Check OpenAI API status"],
                    "affected_metrics": [],
                },
                "error": str(e),
            }

    async def send_drift_alert(
        self, model_type: str, drift_score: float, threshold: float, details: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Send automatic drift alert to Java."""
        message = (
            f"Drift detectado no modelo {model_type} - "
            f"Score: {drift_score:.3f} (threshold: {threshold:.3f})"
        )
        
        if details:
            if "current_metrics" in details and "reference_metrics" in details:
                message += f"\nMétricas atuais vs referência: {details}"

        try:
            result = await self.java_client.create_alert(
                team_tag="IA",
                alert_type=AlertType.DRIFT,
                message=message
            )
            logger.info("drift_alert_sent", model_type=model_type, drift_score=drift_score)
            return result
        except Exception as e:
            logger.error("drift_alert_failed", error=str(e))
            raise

    async def send_confidence_alert(
        self,
        model_version: str,
        confidence: float,
        threshold: float,
        team_tag: str,
        details: str
    ) -> Dict[str, Any]:
        """Send low confidence alert to Java."""
        message = f"Low confidence detected for model {model_version}. Confidence: {confidence:.2%}, Threshold: {threshold:.2%}. {details}"
        try:
            return await self.java_client.create_alert(
                team_tag=team_tag,
                alert_type=AlertType.LOW_CONFIDENCE,
                message=message
            )
        except Exception as e:
            logger.error("failed_to_send_confidence_alert", error=str(e))
            return {}

    async def send_anomaly_alert(
        self,
        model_version: str,
        anomaly_score: float,
        team_tag: str,
        details: str
    ) -> Dict[str, Any]:
        """Send anomaly alert to Java."""
        message = f"Anomaly detected by model {model_version}. Score: {anomaly_score:.3f}. {details}"
        try:
            return await self.java_client.create_alert(
                team_tag=team_tag,
                alert_type=AlertType.ANOMALY,
                message=message
            )
        except Exception as e:
            logger.error("failed_to_send_anomaly_alert", error=str(e))
            return {}

    async def send_failure_alert(
        self,
        operation: str,
        error_message: str,
        team_tag: str
    ) -> Dict[str, Any]:
        """Send failure alert to Java."""
        message = f"Operation {operation} failed. Error: {error_message}"
        try:
            return await self.java_client.create_alert(
                team_tag=team_tag,
                alert_type=AlertType.FAILURE,
                message=message
            )
        except Exception as e:
            logger.error("failed_to_send_failure_alert", error=str(e))
            return {}

    async def send_communication_error_alert(
        self, target_service: str, error_message: str
    ) -> Dict[str, Any]:
        """Send communication error alert to Java."""
        message = f"Erro de comunicação com {target_service}: {error_message}"

        try:
            result = await self.java_client.create_alert(
                team_tag="IA",
                alert_type=AlertType.COMMUNICATION_ERROR,
                message=message
            )
            logger.info("communication_error_alert_sent", target=target_service)
            return result
        except Exception as e:
            logger.error("communication_error_alert_failed", error=str(e))
            raise

    async def send_retrain_alert(
        self, model_type: str, reason: str, new_version: str
    ) -> Dict[str, Any]:
        """Send automatic retrain notification to Java."""
        message = (
            f"Retreinamento automático executado para {model_type}. "
            f"Razão: {reason}. Nova versão: {new_version}"
        )

        try:
            result = await self.java_client.create_alert(
                team_tag="IA",
                alert_type=AlertType.RETRAIN,
                message=message
            )
            logger.info("retrain_alert_sent", model_type=model_type, version=new_version)
            return result
        except Exception as e:
            logger.error("retrain_alert_failed", error=str(e))
            raise

    def _build_context(
        self,
        predictions: Dict[str, Any],
        drift_info: Dict[str, Any],
        anomalies: Dict[str, Any],
        context: Dict[str, Any],
    ) -> str:
        """Build context text for the LLM."""
        context_parts = ["# System Status Report\n"]

        # Predictions summary
        if predictions:
            context_parts.append("## Predictions")
            context_parts.append(f"- Model: {predictions.get('model_id', 'unknown')}")
            context_parts.append(
                f"- Confidence: {predictions.get('confidence_score', 0):.2%}"
            )

            if "predictions" in predictions:
                pred_data = predictions["predictions"]
                if isinstance(pred_data, dict) and "predictions" in pred_data:
                    pred_values = pred_data["predictions"]
                    context_parts.append(
                        f"- Predicted values: {len(pred_values)} data points"
                    )
                    context_parts.append(
                        f"- Range: {min(pred_values):.2f} to {max(pred_values):.2f}"
                    )

        # Drift information
        if drift_info and drift_info.get("is_drifted"):
            context_parts.append("\n## ⚠️ Drift Detected")
            context_parts.append(f"- Drift score: {drift_info.get('drift_score', 0):.3f}")
            context_parts.append(f"- Threshold: {drift_info.get('threshold', 0):.3f}")
            context_parts.append(f"- Type: {drift_info.get('drift_type', 'unknown')}")

        # Anomalies
        if anomalies and anomalies.get("anomalies_detected", 0) > 0:
            context_parts.append("\n## 🔴 Anomalies Detected")
            context_parts.append(
                f"- Count: {anomalies['anomalies_detected']} out of {anomalies.get('total_samples', 0)}"
            )
            context_parts.append(
                f"- Anomaly rate: {anomalies.get('anomaly_rate', 0):.2%}"
            )

        # Additional context
        if context:
            context_parts.append("\n## Context")
            for key, value in context.items():
                context_parts.append(f"- {key}: {value}")

        return "\n".join(context_parts)

    def _determine_alert_type(
        self, drift_info: Dict[str, Any], anomalies: Dict[str, Any], alert_data: Dict[str, Any]
    ) -> str:
        """Determine Java alert type based on conditions."""
        if drift_info and drift_info.get("is_drifted"):
            return AlertType.DRIFT
        
        if anomalies and anomalies.get("anomalies_detected", 0) > 0:
            anomaly_rate = anomalies.get("anomaly_rate", 0)
            if anomaly_rate > 0.1:  # More than 10% anomalies
                return AlertType.ANOMALY
        
        severity = alert_data.get("severity", "low")
        if severity in ["high", "critical"]:
            return AlertType.FAILURE
        
        return AlertType.ANOMALY  # Default

    def _build_java_message(
        self,
        alert_data: Dict[str, Any],
        predictions: Dict[str, Any],
        drift_info: Dict[str, Any],
        anomalies: Dict[str, Any]
    ) -> str:
        """Build detailed message for Java alert system."""
        parts = [alert_data.get("message", "Alert generated by IA system")]
        
        if drift_info and drift_info.get("is_drifted"):
            parts.append(f"\nDrift Score: {drift_info.get('drift_score', 0):.3f}")
        
        if anomalies and anomalies.get("anomalies_detected", 0) > 0:
            parts.append(
                f"\nAnomalias: {anomalies['anomalies_detected']} ({anomalies.get('anomaly_rate', 0):.2%})"
            )
        
        if predictions:
            parts.append(f"\nModel: {predictions.get('model_id', 'unknown')}")
            parts.append(f"Confidence: {predictions.get('confidence_score', 0):.2%}")
        
        recommendations = alert_data.get("recommendations", [])
        if recommendations:
            parts.append("\nRecomendações:")
            for rec in recommendations[:3]:  # Limit to 3 recommendations
                parts.append(f"- {rec}")
        
        return "\n".join(parts)

    async def close(self) -> None:
        """Close the OpenAI client."""
        await self.client.close()
        await self.java_client.close()
