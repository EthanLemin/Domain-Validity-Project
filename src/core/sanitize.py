from __future__ import annotations

import re
from typing import Any


# ---------------------------------------------------------------------------
# Domain validation
# ---------------------------------------------------------------------------

_DOMAIN_RE = re.compile(
    r'^(?:[a-zA-Z0-9](?:[a-zA-Z0-9\-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}$'
)

MAX_DOMAIN_LENGTH = 253  # RFC 1035

def validate_domain(domain: str) -> str:
    """
    Validate and normalize a domain string.
    Raises ValueError if the domain is invalid.
    """
    if not isinstance(domain, str):
        raise ValueError(f"Domain must be a string, got {type(domain)}")

    domain = domain.strip().lower()

    if not domain:
        raise ValueError("Domain cannot be empty.")

    if len(domain) > MAX_DOMAIN_LENGTH:
        raise ValueError(f"Domain exceeds maximum length of {MAX_DOMAIN_LENGTH} characters.")

    if not _DOMAIN_RE.match(domain):
        raise ValueError(f"Invalid domain format: {domain!r}")

    return domain


# ---------------------------------------------------------------------------
# Prompt injection sanitization
# ---------------------------------------------------------------------------

_PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(all\s+)?previous\s+instructions",
    r"you\s+are\s+now",
    r"new\s+instructions",
    r"system\s*:",
    r"<\s*system\s*>",
    r"assistant\s*:",
    r"forget\s+(everything|all)",
]

_PROMPT_INJECTION_RE = re.compile(
    "|".join(_PROMPT_INJECTION_PATTERNS),
    re.IGNORECASE,
)

def sanitize_for_prompt(value: str, field_name: str = "field") -> str:
    """
    Sanitize a string before injecting it into an LLM prompt.
    Strips prompt injection attempts and control characters.
    """
    if not isinstance(value, str):
        value = str(value)

    # Strip control characters
    value = re.sub(r'[\x00-\x1f\x7f]', '', value)

    # Truncate to a safe length
    value = value[:500]

    # Flag prompt injection attempts
    if _PROMPT_INJECTION_RE.search(value):
        return f"[sanitized {field_name}]"

    return value.strip()


def sanitize_dict(data: dict[str, Any], max_depth: int = 5) -> dict[str, Any]:
    """
    Recursively sanitize all string values in a dict for prompt injection.
    """
    if max_depth <= 0:
        return {}

    sanitized = {}
    for key, value in data.items():
        if isinstance(value, str):
            sanitized[key] = sanitize_for_prompt(value, field_name=key)
        elif isinstance(value, dict):
            sanitized[key] = sanitize_dict(value, max_depth=max_depth - 1)
        elif isinstance(value, list):
            sanitized[key] = sanitize_list(value, max_depth=max_depth - 1)
        else:
            sanitized[key] = value

    return sanitized


def sanitize_list(data: list, max_depth: int = 5) -> list:
    """
    Recursively sanitize all string values in a list for prompt injection.
    """
    if max_depth <= 0:
        return []

    sanitized = []
    for item in data:
        if isinstance(item, str):
            sanitized.append(sanitize_for_prompt(item))
        elif isinstance(item, dict):
            sanitized.append(sanitize_dict(item, max_depth=max_depth - 1))
        elif isinstance(item, list):
            sanitized.append(sanitize_list(item, max_depth=max_depth - 1))
        else:
            sanitized.append(item)

    return sanitized