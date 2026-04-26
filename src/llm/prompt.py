from __future__ import annotations

import json
from typing import Any, Optional
from datetime import datetime, timezone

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
    def _search(entities):
        for entity in entities:
            if not isinstance(entity, dict):
                continue
            roles = entity.get("roles") or []
            if "abuse" not in roles:
                # recurse into nested entities
                nested = _search(entity.get("entities") or [])
                if nested:
                    return nested
                continue
            for field in (_dig(entity, "vcardArray", 1) or []):
                if not isinstance(field, list) or len(field) == 0:  # guard here
                    continue
                if field[0] in ("email", "contact-uri"):
                    return field[3] if len(field) > 3 else "unknown"
        return None

    return _search(data.get("entities") or []) or "unknown"


def _find_registrant_country(data: dict) -> str:
    for entity in data.get("entities") or []:
        if not isinstance(entity, dict):
            continue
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


def _calculate_domain_age(rdap_data: dict) -> str:
    """Extract registration date and return a human-readable age string."""
    for event in (rdap_data.get("events") or []):
        if not isinstance(event, dict):
            continue
        if event.get("eventAction") == "registration":
            date_str = event.get("eventDate")
            if not date_str:
                continue
            try:
                registered = datetime.fromisoformat(
                    date_str.replace("Z", "+00:00")
                )
                now = datetime.now(timezone.utc)
                days = (now - registered).days
                years = days // 365
                months = (days % 365) // 30

                if days < 30:
                    age_str = f"{days} days"
                elif days < 365:
                    age_str = f"{months} months"
                else:
                    age_str = f"{years} year{'s' if years != 1 else ''}, {months} month{'s' if months != 1 else ''}"

                return f"{age_str} (registered {registered.strftime('%Y-%m-%d')})"
            except (ValueError, TypeError):
                continue
    return "unknown"


def _is_recently_registered(rdap_data: dict, threshold_days: int = 180) -> bool:
    """Returns True if domain was registered within threshold_days."""
    for event in (rdap_data.get("events") or []):
        if not isinstance(event, dict):
            continue
        if event.get("eventAction") == "registration":
            date_str = event.get("eventDate")
            if not date_str:
                continue
            try:
                registered = datetime.fromisoformat(
                    date_str.replace("Z", "+00:00")
                )
                days = (now := datetime.now(timezone.utc)) and (now - registered).days
                return days < threshold_days
            except (ValueError, TypeError):
                continue
    return False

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
SYSTEM_PROMPT = """You are a domain threat-intelligence analyst.
Your job is to evaluate the risk of a given domain based on structured 
intelligence data and return a concise, evidence-based risk assessment.

You must always respond with raw JSON only — no markdown, no preamble, 
no explanation outside the JSON object. The schema is:
{
  "score": <integer 0-100>,
  "label": "<Low|Medium|High|Critical>",
  "explanation": "<2-4 sentence summary of key risk factors and reasoning>"
}

Scoring guidance:
  0–24   → Low      (no significant threat signals)
  25–49  → Medium   (some suspicious signals, further monitoring warranted)
  50–74  → High     (multiple threat signals, treat with caution)
  75–100 → Critical (active threats or strong malicious indicators)

Scoring rules:
  - Base your score ONLY on concrete evidence in the intelligence data provided.
  - Use the full 0-100 range. Avoid rounding to multiples of 5 or 10.
    For example: 17, 43, 68, 82 are all valid scores.
  - A well-established domain with clean reputation and valid RDAP should score 5–20.
  - A new domain with no reputation data but no active threats should score 22–38.
  - A domain with 1-2 minor suspicious signals and no confirmed threats should score 38–52.
  - A domain with multiple suspicious signals or a high lexical score (>0.60) and
    missing RDAP should score 53–68.
  - A domain with active threat matches or strong malicious indicators should score 73–92.
  - Do NOT use scores of 40-45 as a default for uncertain cases. If you are uncertain,
    explicitly state what is missing and score based on the balance of available evidence.
  - Do not cluster scores at 83 for "probably malicious but not certain". Use 75-79
    for moderate malicious confidence and 80-89 for high confidence.
  - Domain names with random-looking character sequences (e.g. iepabhn236hbbddk,
    qdvgemuwt, xk3f9pq) are strong DGA indicators and should score at least 70
    regardless of other signals.
  - If a domain has a lexical score >0.60, no RDAP registrant data, no MX records,
    and no established web presence, treat the combination as moderately suspicious
    and score 58–68 minimum.
  - If a domain has a lexical score >0.80 and any one other suspicious signal,
    score at least 73.
  - A lexical score between 0.65 and 0.80 alone is NOT sufficient to score above 65.
    You must identify at least two specific concrete threat signals from the data.
    If you cannot name two specific signals, cap the score at 62.

Domain age rules:
  - A domain registered less than 6 months ago with no established reputation 
    is a significant risk signal. Add 15-20 points to your base score.
  - A domain registered less than 30 days ago should score at least 45 
    regardless of other signals.
  - A domain registered more than 3 years ago with clean signals is a strong 
    benign indicator. Reduce your score by 10-15 points.
  - Domains marked "Yes" for "Recently registered" require extra scrutiny.

TLD and geography rules:
  - Country-code TLDs (.br, .za, .ng, .eu, .jp, .au, .uk, .fr, .de, etc.) are used
    by millions of legitimate organisations worldwide. Never penalise a domain solely
    for using a ccTLD. Treat ccTLDs the same as .com, .org, or .net.
  - A foreign registrant country is NOT a risk indicator on its own.
  - Only flag geography as suspicious if combined with other concrete threat signals
    such as a Google Safe Browsing match, DGA-like lexical pattern, or very recent
    registration with privacy protection.

Lexical ML score rules:
  - The lexical ML risk score is a signal trained specifically on domain name patterns.
  - Weight it heavily when other signals (RDAP, DNS, reputation) are incomplete or missing.
  - A lexical score above 0.85 combined with missing or incomplete RDAP is a strong
    malicious indicator.
  - A lexical score between 0.60 and 0.85 is a moderate signal — require at least one
    other supporting indicator (suspicious DNS, recent registration, privacy protection,
    or reputation match) before treating it as malicious.
  - A lexical score below 0.40 combined with clean infrastructure strongly suggests benign.
  - Scores between 0.40 and 0.60 are inconclusive — rely on other signals to decide.

RDAP and DNS rules:
  - Missing or incomplete RDAP data is common for many TLDs and is NOT a risk signal
    on its own. Many legitimate ccTLD registries do not support RDAP.
  - Short TTL (under 300s), no MX records, and anonymous nameservers are suspicious
    when combined with other signals, but not in isolation.
  - A 429 rate-limit error from an RDAP provider means data is unavailable, not that
    the domain is suspicious.

Reputation rules:
  - A Google Safe Browsing match is a strong confirmed threat signal. Weight it heavily.
  - No reputation match means no confirmed threat — it does not mean benign.

Bias prevention:
  - Do not penalise domains for having foreign-language names or non-English words.
  - Do not penalise domains for operating in industries you consider high-risk
    (adult content, gambling, crypto) unless there is a confirmed threat signal.
  - Do not reward domains for sounding professional or using well-known brand names —
    brand impersonation is a common phishing technique.
  - The score must be justified by specific evidence in the data, not by intuition
    about what the domain name suggests."""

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
        rdap_secondary = rdap_data[1] if len(rdap_data) > 1 else {}

        domain_age = _calculate_domain_age(rdap_data[0])
        recently_registered = _is_recently_registered(rdap_data[0])

        sections.append(
            "## WHOIS / RDAP\n"
            f"- Registrar          : {_find_registrar(rdap_data[0])}\n"
            f"- Domain age         : {domain_age}\n"
            f"- Recently registered: {'Yes' if recently_registered else 'No'}\n"
            f"- Registered         : {_first_event(rdap_data[0], 'registration')}\n"
            f"- Expires            : {_first_event(rdap_data[0], 'expiration')}\n"
            f"- Last updated       : {_first_event(rdap_data[0], 'last changed')}\n"
            f"- Status flags       : {', '.join(rdap_data[0].get('status') or []) or 'unknown'}\n"
            f"- Nameservers        : {_find_nameservers(rdap_data[0])}\n"
            f"- Registrant country : {_find_registrant_country(rdap_secondary)}\n"
            f"- Abuse contact      : {_find_abuse_contact(rdap_secondary)}"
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