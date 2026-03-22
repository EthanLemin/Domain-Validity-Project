from __future__ import annotations

import json
from typing import Any, Optional
from core.sanitize import sanitize_dict, sanitize_list

# ---------------------------------------------------------------------------
# RDAP helpers
# ---------------------------------------------------------------------------

def _dig(obj: Any, *keys) -> Any:
    for k in keys:
        try:
            obj = obj[k]
        except (KeyError, IndexError, TypeError):
            return None
    return obj


def _first_event(rdap: dict, event_action: str) -> str:
    for event in rdap.get("events") or []:
        if event.get("eventAction", "").lower() == event_action.lower():
            return event.get("eventDate", "unknown")
    return "unknown"


def _find_registrar(rdap: dict) -> str:
    for entity in rdap.get("entities") or []:
        if "registrar" in (entity.get("roles") or []):
            name = _dig(entity, "vcardArray", 1, 1, 3)
            if name:
                return str(name)
    return "unknown"


def _find_nameservers(rdap: dict) -> str:
    return ", ".join(
        ns.get("ldhName", "") for ns in (rdap.get("nameservers") or [])
    ) or "unknown"


def _find_abuse_contact(data: dict) -> str:
    def _search(entities: list) -> Optional[str]:
        for entity in entities:
            if "abuse" in (entity.get("roles") or []):
                for field in (_dig(entity, "vcardArray", 1) or []):
                    if not isinstance(field, list):
                        continue
                    if field[0] in ("email", "contact-uri"):
                        return field[3] if len(field) > 3 else None
            result = _search(entity.get("entities") or [])
            if result:
                return result
        return None
    return _search(data.get("entities") or []) or "unknown"


def _find_registrant_country(data: dict) -> str:
    for entity in data.get("entities") or []:
        if "registrant" not in (entity.get("roles") or []):
            continue
        for field in (_dig(entity, "vcardArray", 1) or []):
            if not isinstance(field, list) or len(field) == 0:
                continue
            if field[0] != "adr":
                continue
            params = field[1] if len(field) > 1 and isinstance(field[1], dict) else {}
            if params.get("cc"):
                return params["cc"]
            adr_val = field[3] if len(field) > 3 else None
            if isinstance(adr_val, list) and adr_val:
                country = str(adr_val[-1]).strip()
                if country:
                    return country
    return "unknown"


# ---------------------------------------------------------------------------
# DNS helpers
# ---------------------------------------------------------------------------

def _dns_records(dns_data: dict, record_type: str) -> str:
    entry = dns_data.get(record_type)
    if not entry or not entry.get("records"):
        return "none"
    return ", ".join(entry["records"])


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a domain threat-intelligence analyst. \
Your job is to evaluate the risk of a given domain based on structured \
intelligence data and return a concise, evidence-based risk assessment.

You must always respond with raw JSON only — no markdown, no preamble, \
no explanation outside the JSON object. The schema is:

{
  "score": <integer 0-100>,
  "explanation": "<2-4 sentence summary of key risk factors and reasoning>"
}

Scoring guidance:
  0–24   → Low       (no significant threat signals)
  25–49  → Medium    (some suspicious signals, further monitoring warranted)
  50–74  → High      (multiple threat signals, treat with caution)
  75–100 → Critical  (active threats or strong malicious indicators)

Scoring rules:
  - A well-established domain with a reputable registrar and clean reputation should score 5–15.
  - A new domain with no reputation data but no active threats should score 20–35.
  - A domain with suspicious signals but no confirmed threats should score 40–60.
  - A domain with active threat matches or strong malicious indicators should score 75–100.
  - Do NOT return 0 or 1 unless you have extremely high confidence the domain is completely benign.
  - The score must reflect the explanation — if the explanation says low risk, the score must be in the 0–24 range."""

# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def build_user_prompt(
    domain: str,
    *,
    rdap_data: Optional[list[dict[str, Any]]] = None,
    reputation_data: Optional[dict[str, Any]] = None,
    dns_data: Optional[dict[str, Any]] = None,
    lexical_data: Optional[dict[str, Any]] = None,
) -> str:
    sections: list[str] = []

    rdap_data       = [sanitize_dict(d) for d in rdap_data] if rdap_data else None
    reputation_data = sanitize_dict(reputation_data) if reputation_data else None
    dns_data        = sanitize_dict(dns_data) if dns_data else None
    lexical_data    = sanitize_dict(lexical_data) if lexical_data else None

    if not rdap_data and not reputation_data and not dns_data and not lexical_data:
        return None

    if rdap_data and len(rdap_data) > 0:
        sections.append(
            "## WHOIS / RDAP\n"
            f"- Registrar          : {_find_registrar(rdap_data[0])}\n"
            f"- Registered         : {_first_event(rdap_data[0], 'registration')}\n"
            f"- Expires            : {_first_event(rdap_data[0], 'expiration')}\n"
            f"- Last updated       : {_first_event(rdap_data[0], 'last changed')}\n"
            f"- Status flags       : {', '.join(rdap_data[0].get('status') or []) or 'unknown'}\n"
            f"- Nameservers        : {_find_nameservers(rdap_data[0])}\n"
            f"- Registrant country : {_find_registrant_country(rdap_data[1])}\n"
            f"- Abuse contact      : {_find_abuse_contact(rdap_data[1])}"
        )

    if reputation_data:
        matches = reputation_data.get("matches") or []
        if matches:
            threat_types = ", ".join(m.get("threatType", "UNKNOWN") for m in matches)
            sections.append(
                "## Reputation (Google Safe Browsing)\n"
                f"- THREAT DETECTED : {threat_types}\n"
                f"- Match count     : {len(matches)}"
            )
        else:
            sections.append(
                "## Reputation (Google Safe Browsing)\n"
                "- No active threat matches found."
            )

    if dns_data:
        sections.append(
            "## DNS\n"
            f"- A     : {_dns_records(dns_data, 'A')}\n"
            f"- AAAA  : {_dns_records(dns_data, 'AAAA')}\n"
            f"- CNAME : {_dns_records(dns_data, 'CNAME')}\n"
            f"- MX    : {_dns_records(dns_data, 'MX')}\n"
            f"- NS    : {_dns_records(dns_data, 'NS')}\n"
            f"- TXT   : {_dns_records(dns_data, 'TXT')}\n"
            f"- SOA   : {_dns_records(dns_data, 'SOA')}"
        )

    if lexical_data:
        risk_score = lexical_data.get("risk_score", "N/A")
        risk_fmt = f"{risk_score:.4f}" if isinstance(risk_score, float) else str(risk_score)
        sections.append(
            "## Lexical ML Analysis\n"
            f"- Predicted label : {lexical_data.get('predicted_label', 'unknown')}\n"
            f"- Maliciousness probability : {risk_fmt}  (0.0=benign, 1.0=malicious)\n"
            f"- Note: scores near 0.5 are inconclusive and should not be treated as strong signals\n"
            f"- Probabilities   : {json.dumps(lexical_data.get('probabilities', {}))}\n"
            f"- Model           : {lexical_data.get('model_name', 'unknown')} "
            f"v{lexical_data.get('model_version', 'unknown')}"
        )

    intelligence_block = "\n\n".join(sections) if sections else "No intelligence data available."

    return (
        f"Assess the risk of the domain **{domain}** "
        f"using the intelligence data below.\n\n"
        f"---\n{intelligence_block}\n---"
    )