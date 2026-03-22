from __future__ import annotations
from typing import Any, Optional
from core.http_client import HTTPClient
import logging
import asyncio

RDAP_BASE = 'https://rdap.verisign.com/com/v1/domain/'

class RDAPClient:
    def __init__(
        self,
        logger: logging.Logger,
        http: HTTPClient,
    ) -> None:
        self.logger = logger
        self.http = http
        self.logger.info("RDAP Client initialized.")

    async def lookup(self, domain: str) -> Optional[dict[str, Any]]:
        url = domain if domain.startswith("http") else RDAP_BASE + domain
        result = await self.http.get_json(url)
        if result is None:
            self.logger.error(f"RDAP lookup failed for: {url}")
        return result

    async def collect(self, domain: str) -> list[dict[str, Any]]:
        self.logger.info(f"Fetching RDAP data for: {domain}")

        results = []
        initial = await self.lookup(domain)
        if not initial:
            self.logger.warning(f"Failed to fetch RDAP data for: {domain}")
            return results

        self.logger.info(f"Initial RDAP data fetched ({len(initial)} keys)")
        results.append(initial)

        # Fire all supplemental requests concurrently
        supplemental_urls = [
            link.get("href")
            for link in (initial.get("links") or [])
            if link.get("rel") == "related" and link.get("href")
        ]

        if supplemental_urls:
            supplemental_results = await asyncio.gather(
                *[self.lookup(url) for url in supplemental_urls]
            )
            for url, supplemental in zip(supplemental_urls, supplemental_results):
                if supplemental:
                    self.logger.info(f"Supplemental RDAP data fetched ({len(supplemental)} keys)")
                    results.append(supplemental)
                else:
                    self.logger.warning(f"Supplemental RDAP lookup returned no data for: {url}")

        return results