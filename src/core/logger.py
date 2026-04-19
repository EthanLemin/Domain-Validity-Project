from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
import sys

class Logger:
    def __init__(
        self,
        log_dir: Path,
        level: int = logging.INFO,
        *,
        name: str = "Domain Validity",
    ) -> None:
        self._name = name
 
        # Create log directory and file for this session
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        log_file = log_dir / f"{timestamp}.log"
 
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
 
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
 
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
 
        self._logger = logging.getLogger(name)
        self._logger.setLevel(level)
        self._logger.addHandler(file_handler)
        self._logger.addHandler(console_handler)
 
        self._logger.propagate = False
 
        self._logger.info(f"Logger Initiated. File stored at: {log_file}")
 
    # Get a child logger for a specific component (e.g. "rdap", "reputation", "lexical")
    def get_child(self, name: str) -> logging.Logger:
        """
        Return a child logger for a specific component.
        Inherits all handlers and level from the parent automatically.
 
        Example:
            rdap_client = RDAPClient(http, logger=logger.get_child("rdap"))
            # Logs as: domain_validity.rdap
        """
        return self._logger.getChild(name)
    
    # Convenience methods for logging at various levels
    def info(self, msg: str, *args, **kwargs) -> None:
        self._logger.info(msg, *args, **kwargs)

    def warning(self, msg: str, *args, **kwargs) -> None:
        self._logger.warning(msg, *args, **kwargs)

    def error(self, msg: str, *args, **kwargs) -> None:
        self._logger.error(msg, *args, **kwargs)

    def debug(self, msg: str, *args, **kwargs) -> None:
        self._logger.debug(msg, *args, **kwargs)

    def critical(self, msg: str, *args, **kwargs) -> None:
        self._logger.critical(msg, *args, **kwargs)

    def exception(self, msg: str, *args, **kwargs) -> None:
        self._logger.exception(msg, *args, **kwargs)

    @property
    def underlying(self) -> logging.Logger:
        return self._logger