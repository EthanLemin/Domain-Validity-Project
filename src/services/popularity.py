from __future__ import annotations
 
import csv
import io
import time
import zipfile
from pathlib import Path

from core.http_client import HTTPClient
from core.logger import Logger
from llm.scorer import ScoringResult

TRANCO_URL   = "https://tranco-list.eu/top-1m.csv.zip"
PREFILTER_SCORE = 10


def _needs_refresh(path: Path, max_age_days: int) -> bool:
    if not path.exists():
        return True
    age_days = (time.time() - path.stat().st_mtime) / 86400
    return age_days > max_age_days

def _save_cache(path: Path, domains: set[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(sorted(domains)), encoding="utf-8")

def _load_cache(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return set(path.read_text(encoding="utf-8").splitlines())

def _score_to_label(score: int) -> str:
    if score < 25: return "Low"
    if score < 50: return "Medium"
    if score < 75: return "High"
    return "Critical"


class PopularityList:
    def __init__(
        self,
        logger: Logger,
        http: HTTPClient,
        cache_path: Path,
        max_age_days: int,
    ) -> None:
        self.logger = logger
        self.http = http

        self._cache_path = cache_path / "tranco.txt"
        self._domains: set[str] = set()
        self._loaded = False
        self._max_age_days = max_age_days

    async def load(self, force_refresh: bool = False) -> None:
        if not force_refresh and not _needs_refresh(self._cache_path, self._max_age_days):
            self._domains = _load_cache(self._cache_path)
            self._loaded = True
            self.logger.info(f"Tranco list loaded from cache - {len(self._domains):,} domains.")
            return
        
        try:
            self.logger.info("Downloading Tranco Top-1M List...")
            raw = await self.http.get_bytes(TRANCO_URL)
            domains = self._parse_zip(raw)
            _save_cache(self._cache_path, domains)
            self._domains = domains
            self.logger.info(f"Tranco list downloaded and cached - {len(self._domains):,} domains.")
        except Exception as e:
            self.logger.warning(f"Failed to load Tranco list: {e}")
            if self._cache_path.exists():
                self.logger.info("Loading Tranco list from existing cache...")
                self._domains = _load_cache(self._cache_path)
                self.logger.warning(f"Loaded Tranco list from stale cache - {len(self._domains):,} domains.")
            else:
                self.logger.error("No cached Tranco list available.")
                self._domains = set()

        self._loaded = True

    @staticmethod
    def _parse_zip(raw: bytes) -> set[str]:
        domains: set[str] = set()
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            name = zf.namelist()[0]
            with zf.open(name) as f:
                reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8"))
                for row in reader:
                    if len(row) >= 2:
                        domains.add(row[1].strip().lower())
        return domains
    
    @property
    def size(self) -> int:
        return len(self._domains)
    
    @property
    def loaded(self) -> bool:
        return self._loaded 

    def lookup(self, domain: str) -> ScoringResult | None:
        """
        Check if a domain or any of its parent domains is in the Tranco list.

        Returns a ScoringResult with a Low prefilter score if popular,
        or None if not found — so the caller can use a simple `if result := popularity.lookup(domain)` check.
        """
        if not self._loaded or not self._domains:
            return None

        domain = domain.strip().lower()
        parts = domain.split(".")

        for i in range(len(parts) - 1):
            candidate = ".".join(parts[i:])
            if candidate in self._domains:
                return ScoringResult(
                    domain=domain,
                    score=PREFILTER_SCORE,
                    label=_score_to_label(PREFILTER_SCORE),
                    explanation=f"Domain matched Tranco top-1M list (via '{candidate}'). Established legitimate domain with significant web traffic.",
                    model="tranco-prefilter",
                )

        return None