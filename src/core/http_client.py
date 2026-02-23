from __future__ import annotations
from typing import Any, Optional
import requests

"""
HTTPClient is a simple wrapper around requests.Session to provide a convenient interface
for making HTTP GET requests and parsing JSON responses. It includes error handling to 
manage request exceptions gracefully.
Example usage:
    client = HTTPClient(timeout=5.0, headers={'User-Agent': 'MyApp/1.0'})
    data = client.get_json('https://api.example.com/data')
    if data:
        print(data)
"""
class HTTPClient:
    def __init__(self, *, timeout: float = 10.0, headers: Optional[dict[str, str]] = None):
        self.timeout = timeout
        self.session = requests.Session()
        if headers:
            self.session.headers.update(headers)

    def get_json(
        self, 
        url: str, 
        *, 
        params: Optional[dict[str, str]] = None
    ) -> Optional[dict[str, Any]]:
        try:
            resp = self.session.get(
                url, 
                params=params,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as e:
            print(f"Request failed: {e}")
            return None
        
    def post_json(
        self, 
        url: str, 
        *, 
        json: Optional[dict[str, Any]] = None,
        params: Optional[dict[str, str]] = None
    ) -> Optional[dict[str, Any]]:
        try:
            resp = self.session.post(
                url, 
                json=json,
                params=params,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as e:
            print(f"Request failed: {e}")
            return None