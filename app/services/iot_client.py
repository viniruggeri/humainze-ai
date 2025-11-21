"""Client for IoT service communication."""
from typing import Any, Dict

from app.core.config import get_settings
from app.services.base_client import BaseHTTPClient


class IoTClient(BaseHTTPClient):
    """HTTP client for IoT service."""

    def __init__(self):
        settings = get_settings()
        super().__init__(base_url=settings.iot_base_url)

    async def send_device_data(self, device_data: Dict[str, Any]) -> Dict[str, Any]:
        """Send device data to IoT service."""
        response = await self.post("/api/devices/data", json=device_data)
        return response.json()

    async def health_check(self) -> bool:
        """Check IoT service health."""
        try:
            response = await self.get("/health")
            return response.status_code == 200
        except Exception:
            return False
