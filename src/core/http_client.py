from __future__ import annotations
from typing import Any, Optional
import httpx
import logging

class HTTPClient:
    def __init__(
        self,
        logger: logging.Logger,
        *,
        timeout: float = 10.0,
    ):
        self.logger = logger
        self.timeout = timeout
        self.session = httpx.AsyncClient()
        logger.info("HTTP Client initialized.")

    async def get_json(
        self,
        url: str,
        *,
        params: Optional[dict[str, str]] = None,
        headers: Optional[dict[str, str]] = None
    ) -> Optional[dict[str, Any]]:
        try:
            resp = await self.session.get(url, params=params, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as e:
            self.logger.info(f"GET failed with status {e.response.status_code}: {e}")
            return None
        except httpx.RequestError as e:
            self.logger.info(f"GET request error: {e}")
            return None

    async def post_json(
        self,
        url: str,
        *,
        json: Optional[dict[str, Any]] = None,
        params: Optional[dict[str, str]] = None,
        headers: Optional[dict[str, str]] = None
    ) -> Optional[dict[str, Any]]:
        try:
            resp = await self.session.post(url, json=json, params=params, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as e:
            self.logger.error(f"POST failed with status {e.response.status_code}: {e}")
            return None
        except httpx.RequestError as e:
            self.logger.error(f"POST request error: {e}")
            return None

    async def close(self):
        await self.session.aclose()