from __future__ import annotations
from typing import Any, Optional

from core.http_client import HTTPClient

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
    def __init__(self, http: HTTPClient, base_url: str = REPUTATION_BASE, api_key: Optional[str] = None):
        self.http = http
        self.base_url = base_url
        self.api_key = api_key

    def lookup(self, domain: str) -> Optional[dict[str, Any]]:
        url = f"{self.base_url}?key={self.api_key}"
        payload = PAYLOAD_TEMPLATE.copy()
        payload["threatInfo"]["threatEntries"].append({"url": domain})
        return self.http.post_json(url, json=payload)