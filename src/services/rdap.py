from __future__ import annotations
from typing import Any, Optional
from core.http_client import HTTPClient
import logging

RDAP_BASE = 'https://rdap.verisign.com/com/v1/domain/'

class RDAPClient:
    def __init__(
        self,
        logger: logging.Logger,
        http: HTTPClient,
        base_url: str = RDAP_BASE,
    ) -> None:
        self.logger = logger
        self.http = http
        self.base_url = base_url
        self.logger.info("RDAP Client initialized")

    def lookup(self, domain_or_url: str) -> Optional[dict[str, Any]]:
        url = domain_or_url if domain_or_url.startswith("http") else self.base_url + domain_or_url
        self.logger.info(f"Looking up RDAP data from: {url}")
        result = self.http.get_json(url)
        if result is None:
            self.logger.error(f"RDAP lookup failed for: {url}")
        return result

    def collect(self, domain: str) -> list[dict[str, Any]]:
        """
        Fetch initial RDAP data for a domain, then follow any supplemental
        links found in the response. Returns a list where index 0 is the
        initial result and subsequent entries are supplemental results.
        """
        results = []

        initial = self.lookup(domain)
        if not initial:
            self.logger.warning(f"Failed to fetch RDAP data for: {domain}")
            return results

        self.logger.info(f"Initial RDAP data fetched ({len(initial)} keys)")
        results.append(initial)

        for link in (initial.get("links") or []):
            if link.get("rel") == "related":
                url = link.get("href")
                if not url:
                    continue
                supplemental = self.lookup(url)
                if supplemental:
                    self.logger.info(f"Supplemental RDAP data fetched ({len(supplemental)} keys)")
                    results.append(supplemental)
                else:
                    self.logger.warning(f"Supplemental RDAP lookup returned no data for: {url}")

        return results