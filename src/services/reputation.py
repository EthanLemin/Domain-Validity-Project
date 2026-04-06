from __future__ import annotations

from typing import Any, Optional
from core.http_client import HTTPClient
import logging
import copy

REPUTATION_BASE = "https://safebrowsing.googleapis.com/v4/threatMatches:find"

PAYLOAD_TEMPLATE = {
    "client": {
        "clientId": "Domain Validity",
        "clientVersion": "1.0"
    },
    "threatInfo": {
        "threatTypes": [
            "MALWARE",
            "SOCIAL_ENGINEERING",
            "UNWANTED_SOFTWARE",
            "POTENTIALLY_HARMFUL_APPLICATION",
            "THREAT_TYPE_UNSPECIFIED"
        ],
        "platformTypes": ["ANY_PLATFORM"],
        "threatEntryTypes": ["URL"],
        "threatEntries": []
    }
}

class ReputationClient:
    def __init__(
        self,
        logger: logging.Logger,
        http: HTTPClient,
        api_key: Optional[str] = None,
    ) -> None:
        self.logger = logger
        self.http = http
        self.api_key = api_key
        self.logger.info("Reputation Client initialized.")

    async def collect(self, domain: str) -> Optional[dict[str, Any]]:
        self.logger.info(f"Fetching reputation data for: {domain}")

        domain = f"https://{domain}"

        url = f"{REPUTATION_BASE}?key={self.api_key}"

        payload = copy.deepcopy(PAYLOAD_TEMPLATE)
        payload["threatInfo"]["threatEntries"].append({"url": domain})
        
        result = await self.http.post_json(url, json=payload)

        if result is None:
            self.logger.error(f"Reputation lookup failed for: {domain}")

        return result