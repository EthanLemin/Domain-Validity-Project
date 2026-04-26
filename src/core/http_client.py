from __future__ import annotations

from typing import Any, Optional
import httpx
import logging
import asyncio
import time

class HTTPClient:
    def __init__(
        self,
        logger: logging.Logger,
        *,
        timeout: float = 10.0,
        rate_limit: int = 10,       # max requests per second
        max_concurrent: int = 5,    # max simultaneous requests
    ):
        self.logger = logger
        self.timeout = timeout
        self.session = httpx.AsyncClient()
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._rate_limit = rate_limit
        self._min_interval = 1.0 / rate_limit
        self._last_request_time = 0.0
        self._lock = asyncio.Lock()
        logger.info(f"HTTP Client initialized — rate limit: {rate_limit} req/s, max concurrent: {max_concurrent}.")


    async def _acquire(self) -> None:
        """Enforce rate limit and concurrency limit before each request."""
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request_time
            wait = self._min_interval - elapsed
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_request_time = time.monotonic()


    async def get_bytes(
        self,
        url: str,
        *,
        headers: Optional[dict[str, str]] = None,
        timeout: Optional[float] = None,
    ) -> Optional[bytes]:
        await self._acquire()
        async with self._semaphore:
            try:
                resp = await self.session.get(
                    url,
                    headers=headers,
                    timeout=timeout or self.timeout,
                    follow_redirects=True,
                )
                resp.raise_for_status()
                return resp.content
            except httpx.HTTPStatusError as e:
                self.logger.error(f"GET (bytes) failed with status {e.response.status_code}: {e}")
                return None
            except httpx.RequestError as e:
                self.logger.error(f"GET (bytes) request error: {e}")
                return None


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