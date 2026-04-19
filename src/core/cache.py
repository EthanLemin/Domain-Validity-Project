from __future__ import annotations

import json
import sqlite3
import time
import threading

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from core.logger import Logger

SERVICES = ["rdap", "reputation", "dns", "lexical"]

@dataclass
class CacheEntry:
    domain:     str
    service:    str
    data:       Any
    cached_at:  float
    expires_at: float

    @property
    def is_expired(self) -> bool:
        return time.time() > self.expires_at
    
    @property
    def age_seconds(self) -> float:
        return time.time() - self.cached_at 
    
    @property
    def ttl_remaining(self) -> float:
        return max(0, self.expires_at - time.time())
    

class Cache:
    """
    Two-layer cache for storing service results.
    
    L1: in-memory dict for fast access during runtime
    L2: on-disk SQLite database for persistence across runs
    """
    def __init__(
        self,
        logger: Logger,
        cache_path: Path,
        ttl_lexical: float,
        ttl_rdap: float,
        ttl_dns: float,
        ttl_reputation: float,
    ) -> None:
        self.logger = logger

        self._db_path = cache_path / "cache.db"
        self._conn: Optional[sqlite3.Connection] = None
        self._lock = threading.Lock()

        # L1: in-memory cache {(domain, service): CacheEntry}
        self._l1: dict[tuple[str, str], CacheEntry] = {}

        self._ttls = {
            "lexical":    ttl_lexical,
            "rdap":       ttl_rdap,
            "dns":        ttl_dns,
            "reputation": ttl_reputation,
        }


    def open(self) -> None:
        # Open SQLite connection and create table if needed
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self._db_path),
            check_same_thread=False,
        )

        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._create_tables()

        self.logger.info(f"Cache database opened at {self._db_path}")
        self._log_stats()


    def close(self) -> None:
        # Close SQLite connection
        if self._conn:
            self._conn.close()
            self._conn = None
            self.logger.info("Cache database connection closed.")


    def _create_tables(self) -> None:
        assert self._conn is not None
        with self._lock:
            for service in SERVICES:
                self._conn.execute(f"""
                    CREATE TABLE IF NOT EXISTS {service}_cache (
                        domain      TEXT PRIMARY KEY,
                        data        TEXT NOT NULL,
                        cached_at   REAL NOT NULL,
                        expires_at  REAL NOT NULL
                    );
                """)
            self._conn.commit()

# ---------------------------------------------------------------------------
# Core functions for get/set cache entries, with L1 and L2 logic
# ---------------------------------------------------------------------------

    def get(
        self,
        domain: str,
        service: str
    ) -> Optional[CacheEntry]:
        """
        Retrieve a cache entry for (domain, service).
        
        Checks L1 first, then L2 (SQLite). Returns None on miss or expiry.
        Expired entries are removed from cache.
        """
        domain = domain.strip().lower()
        key = (domain, service)

        # Check L1
        if key in self._l1:
            entry = self._l1[key]
            if not entry.is_expired:
                self.logger.debug(f"Cache hit (L1) for {service}: {domain}")
                return entry

            self.logger.debug(f"Cache expired (L1) for {service}: {domain}")
            del self._l1[key]

        # Check L2
        entry = self._l2_get(domain, service)
        if entry is None:
            return None
        if entry.is_expired:
            self._l2_delete(domain, service)
            return None
        
        # Promote to L1
        self._l1[key] = entry
        return entry
    

    def set(
        self,
        domain: str,
        service: str,
        data: str
    ) -> None:
        """
        Store a result in both L1 and L2.

        Args:
            domain: The domain name (normalized to lowercase)
            service: The service name (e.g. "rdap", "reputation")
            data: The JSON-serializable data to cache
        """
        domain  = domain.strip().lower()
        ttl     = self._ttls.get(service, 3600) # Default to 1 hour if not specified
        now     = time.time()
        expires = now + ttl
        key     = (domain, service)

        entry = CacheEntry(
            domain      = domain,
            service     = service,
            data        = data,
            cached_at   = now,
            expires_at  = expires
        )

        # Write to L1
        self._l1[key] = entry

        # Write to L2
        self._l2_set(entry)


    def invalidate(self, domain: str, service: Optional[str] = None) -> None:
        """
        Remove chached entries for a domain.

        If service is None, invalidatres all services for the domain.
        """
        domain = domain.strip().lower()

        if service:
            self._l1.pop((domain, service), None)
            self._l2_delete(domain, service)
        else:
            for svc in SERVICES:
                self._l1.pop((domain, svc), None)
                self._l2_delete(domain, svc)

# ---------------------------------------------------------------------------
# SQLLite Helpers
# ---------------------------------------------------------------------------

    def _l2_get(self, domain: str, service: str) -> Optional[CacheEntry]:
        if not self._conn:
            return None
        
        try:
            with self._lock:
                row = self._conn.execute(
                    f"SELECT data, cached_at, expires_at FROM {service}_cache WHERE domain = ?",
                    (domain,)
                ).fetchone()

            if row is None:
                return None
            
            return CacheEntry(
                domain      = domain,
                service     = service,
                data        = json.loads(row[0]),
                cached_at   = row[1],
                expires_at  = row[2]
            )
        except Exception as e:
            self.logger.error(f"Cache L2 get error for {service} {domain}: {e}")
            return None
        

    def _l2_set(self, entry: CacheEntry) -> None:
        if not self._conn:
            return
        
        try:
            with self._lock:
                self._conn.execute(
                    f"""
                    INSERT OR REPLACE INTO {entry.service}_cache
                    (domain, data, cached_at, expires_at) VALUES (?, ?, ?, ?)
                    """, (
                        entry.domain,
                        json.dumps(entry.data),
                        entry.cached_at,
                        entry.expires_at
                    )
                )
                self._conn.commit()
        except Exception as e:
            self.logger.error(f"Cache L2 set error for {entry.service} {entry.domain}: {e}")

    
    def _l2_delete(self, domain: str, service: str) -> None:
        if not self._conn:
            return

        try:
            with self._lock:
                self._conn.execute(
                    f"DELETE FROM {service}_cache WHERE domain = ?",
                    (domain,)
                )
                self._conn.commit()
        except Exception as e:
            self.logger.error(f"Cache L2 delete error for {service} {domain}: {e}")

# ---------------------------------------------------------------------------
# Maintenance and Stats
# ---------------------------------------------------------------------------

    def purge_expired(self) -> int:
        """
        Remove all expired entries from SQLite. 
        Returns the number of entries purged.
        Called periodically (e.g. on startup or via a bvackground task).
        """
        if not self._conn:
            return 0

        now = time.time()
        total_purged = 0

        try:
            with self._lock:
                for service in SERVICES:
                    cursor = self._conn.execute(
                        f"DELETE FROM {service}_cache WHERE expires_at < ?",
                        (now,)
                    )
                    total_purged += cursor.rowcount
                self._conn.commit()
            if total_purged:
                self.logger.info(f"Purged {total_purged} expired cache entries.")
        except Exception as e:
            self.logger.error(f"Error occurred while purging expired cache entries: {e}")
        return total_purged


    def _log_stats(self) -> None:
        # Logs the number of valid cached entries per service in L1 and L2
        if not self._conn:
            return

        now = time.time()

        try:
            for service in SERVICES:
                row = self._conn.execute(
                    f"SELECT COUNT(*) FROM {service}_cache WHERE expires_at > ?",
                    (now,)
                ).fetchone()

                count = row[0] if row else 0

                if count > 0:
                    self.logger.info(f"Cache stats for {service}: {count} valid entries in L2.")
        except Exception as e:
            self.logger.error(f"Error occurred while fetching cache stats: {e}")