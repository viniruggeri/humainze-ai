"""Base HTTP client with retry logic."""
from typing import Any, Dict, Optional

import httpx
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from app.core.config import get_settings
from app.core.logger import get_logger

logger = get_logger(__name__)


class BaseHTTPClient:
    """Base HTTP client with retry and error handling."""

    def __init__(self, base_url: str, timeout: int = 30):
        self.base_url = base_url
        self.timeout = timeout
        self.client = httpx.AsyncClient(base_url=base_url, timeout=timeout)
        settings = get_settings()
        self.retry_attempts = settings.http_retry_attempts
        self.retry_wait_min = settings.http_retry_wait_min
        self.retry_wait_max = settings.http_retry_wait_max

    async def close(self) -> None:
        """Close the HTTP client."""
        await self.client.aclose()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
        reraise=True,
    )
    async def post(
        self, path: str, json: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None
    ) -> httpx.Response:
        """POST request with retry."""
        logger.info("http_post", url=f"{self.base_url}{path}", payload=json)
        response = await self.client.post(path, json=json, headers=headers)
        response.raise_for_status()
        logger.info("http_post_success", url=f"{self.base_url}{path}", status=response.status_code)
        return response

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
        reraise=True,
    )
    async def get(
        self, path: str, params: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None
    ) -> httpx.Response:
        """GET request with retry."""
        logger.info("http_get", url=f"{self.base_url}{path}", params=params)
        response = await self.client.get(path, params=params, headers=headers)
        response.raise_for_status()
        logger.info("http_get_success", url=f"{self.base_url}{path}", status=response.status_code)
        return response
