from __future__ import annotations

from typing import Any, Optional


def dig(obj: Any, *keys) -> Any:
    """
    Safe nested access across dicts and lists.
    Example: dig(d, "entities", 0, "vcardArray", 1)
    Returns None if any key/index is missing.
    """
    for k in keys:
        try:
            obj = obj[k]
        except (KeyError, IndexError, TypeError):
            return None
    return obj


def first_event(rdap: dict, event_action: str) -> str:
    """Return the eventDate for the first matching eventAction, or 'unknown'."""
    for event in rdap.get("events") or []:
        if event.get("eventAction", "").lower() == event_action.lower():
            return event.get("eventDate", "unknown")
    return "unknown"


def find_registrar(rdap: dict) -> str:
    """Extract the registrar display name from the top-level entities list."""
    for entity in rdap.get("entities") or []:
        if "registrar" in (entity.get("roles") or []):
            name = dig(entity, "vcardArray", 1, 1, 3)
            if name:
                return str(name)
    return "unknown"


def find_nameservers(rdap: dict) -> str:
    """Return a comma-separated list of nameserver hostnames."""
    return ", ".join(
        ns.get("ldhName", "") for ns in (rdap.get("nameservers") or [])
    ) or "unknown"


def find_abuse_contact(data: dict) -> str:
    """
    Recursively search entities (and nested sub-entities) for an abuse role,
    returning the first email or contact-uri found.

    Real RDAP from MarkMonitor nests the abuse entity inside the registrar
    entity, so a flat search misses it.
    """
    def _search(entities: list) -> Optional[str]:
        for entity in entities:
            if "abuse" in (entity.get("roles") or []):
                for field in (dig(entity, "vcardArray", 1) or []):
                    if not isinstance(field, list):
                        continue
                    if field[0] in ("email", "contact-uri"):
                        return field[3] if len(field) > 3 else None
            # Recurse into sub-entities
            result = _search(entity.get("entities") or [])
            if result:
                return result
        return None

    return _search(data.get("entities") or []) or "unknown"


def find_registrant_country(data: dict) -> str:
    """
    Extract the registrant country code from supplemental RDAP.

    MarkMonitor encodes it as the 'cc' attribute on the adr vCard field:
        ['adr', {'cc': 'US'}, 'text', [...]]
    Falls back to the last element of the adr value array if cc is absent.
    """
    for entity in data.get("entities") or []:
        if "registrant" not in (entity.get("roles") or []):
            continue
        for field in (dig(entity, "vcardArray", 1) or []):
            if not isinstance(field, list) or field[0] != "adr":
                continue
            # Preferred: cc attribute
            params = field[1] if len(field) > 1 and isinstance(field[1], dict) else {}
            if params.get("cc"):
                return params["cc"]
            # Fallback: last element of structured adr array
            adr_val = field[3] if len(field) > 3 else None
            if isinstance(adr_val, list) and adr_val:
                country = str(adr_val[-1]).strip()
                if country:
                    return country
    return "unknown"