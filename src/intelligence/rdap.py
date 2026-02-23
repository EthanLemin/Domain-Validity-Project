from __future__ import annotations
from typing import Any, Optional

from core.http_client import HTTPClient

RDAP_BASE = 'https://rdap.verisign.com/com/v1/domain/'

class RDAPClient:
    def __init__(self, http: HTTPClient, base_url: str = RDAP_BASE):
        self.http = http
        self.base_url = base_url

    def lookup(self, domain: str) -> Optional[dict[str, Any]]:
        url = self.base_url + domain
        return self.http.get_json(url)

    def supplemental_lookup(self, initial: dict[str, Any]) -> Optional[dict[str, Any]]:
        links = initial.get("links") or []
        if len(links) < 2 or "value" not in links[1]:
            return None
        return self.http.get_json(links[1]["value"])
