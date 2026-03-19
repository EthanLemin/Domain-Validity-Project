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
            "POTENTIALLY_HARMFUL_APPLICATION"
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
        base_url: str = REPUTATION_BASE,
        api_key: Optional[str] = None,
    ) -> None:
        self.logger = logger
        self.http = http
        self.base_url = base_url
        self.api_key = api_key
        self.logger.info("Reputation Client initialized")

    def collect(self, domain: str) -> Optional[dict[str, Any]]:
        self.logger.info(f"Fetching reputation data for: {domain}")

        url = f"{self.base_url}?key={self.api_key}"
        payload = copy.deepcopy(PAYLOAD_TEMPLATE)
        payload["threatInfo"]["threatEntries"].append({"url": domain})

        result = self.http.post_json(url, json=payload)

        if result is None:
            self.logger.error(f"Reputation lookup failed for: {domain}")
            return None

        # matches = result.get("matches") or []
        # if matches:
        #     threat_types = ", ".join(m.get("threatType", "UNKNOWN") for m in matches)
        #     self.logger.warning(f"{len(matches)} threat match(es) found for {domain}: {threat_types}")
        # else:
        #     self.logger.info(f"No threat matches found for: {domain}")

        return result