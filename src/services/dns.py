from __future__ import annotations
from typing import Any, Optional
from core.http_client import HTTPClient
import logging
import asyncio

GOOGLE_BASE = "https://dns.google/resolve"
CLOUDFLARE_BASE = "https://cloudflare-dns.com/dns-query"
QUAD9_BASE = "https://dns.quad9.net/dns-query"

class DNSClient:
    def __init__(
        self,
        logger: logging.Logger,
        http: HTTPClient,
    ) -> None:
        self.logger = logger
        self.http = http
        self.logger.info("DNS Client initialized.")

    def _parse(self, raw_results: dict) -> dict:
        cleaned = {}

        for record_type, data in raw_results.items():
            if not data:
                cleaned[record_type] = None
                continue

            status = data.get("Status", -1)
            answers = data.get("Answer", [])
            authority = data.get("Authority", [])

            cleaned[record_type] = {
                "status": status,
                "success": status == 0,
                "records": [entry.get("data") for entry in answers] if answers else [],
                "authority": [entry.get("data") for entry in authority] if authority else [],
            }

        return cleaned

    async def collect(self, domain: str) -> Optional[dict[str, Any]]:
        self.logger.info(f"Fetching DNS data for: {domain}")

        types = ["A", "AAAA", "CNAME", "MX", "NS", "TXT", "SOA"]
        providers = [GOOGLE_BASE, CLOUDFLARE_BASE, QUAD9_BASE]

        async def fetch_type(record_type: str) -> tuple[str, Any]:
            for provider in providers:
                result = await self.http.get_json(
                    provider,
                    params={
                        "name": domain,
                        "type": record_type,
                        "cd": 0,
                        "do": 1,
                        "edns_client_subnet": "0.0.0.0/0",
                    },
                    headers={"Accept": "application/dns_json"}
                )
                if result:
                    return record_type, result
            return record_type, None

        raw_results = await asyncio.gather(*[fetch_type(t) for t in types])
        results = {record_type: data for record_type, data in raw_results}

        return self._parse(results)
    
