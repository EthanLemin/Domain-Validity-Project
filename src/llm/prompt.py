from __future__ import annotations

import json
from typing import Any, Optional

from llm.rdap_extractor import (
    dig,
    first_event,
    find_registrar,
    find_nameservers,
    find_abuse_contact,
    find_registrant_country,
)

SYSTEM_PROMPT = """You are a domain threat-intelligence analyst. \
Your job is to evaluate the risk of a given domain based on structured \
intelligence data and return a concise, evidence-based risk assessment.

You must always respond with raw JSON only — no markdown, no preamble, \
no explanation outside the JSON object. The schema is:

{
  "score": <integer 0-100>,
  "label": "<Low|Medium|High|Critical>",
  "explanation": "<2-4 sentence summary of key risk factors and reasoning>"
}

Scoring guidance:
  0–24   → Low       (no significant threat signals)
  25–49  → Medium    (some suspicious signals, further monitoring warranted)
  50–74  → High      (multiple threat signals, treat with caution)
  75–100 → Critical  (active threats or strong malicious indicators)"""


# Prompts are assembled from multiple intelligence sources, so the user prompt is built dynamically per request.
def build_user_prompt(
    domain: str,
    *,
    initial_data: Optional[dict[str, Any]] = None,
    supplemental_data: Optional[dict[str, Any]] = None,
    reputation_data: Optional[dict[str, Any]] = None,
    lexical_data: Optional[dict[str, Any]] = None,
) -> str:
    """
    Assemble the per-request user prompt from all available intelligence sources.
    Each section is included only when its data is present.
    """
    sections: list[str] = []

    # WHOIS/RDAP data from the initial query (dig)
    if initial_data:
        sections.append(
            "## WHOIS / RDAP\n"
            f"- Registrar    : {find_registrar(initial_data)}\n"
            f"- Registered   : {first_event(initial_data, 'registration')}\n"
            f"- Expires      : {first_event(initial_data, 'expiration')}\n"
            f"- Last updated : {first_event(initial_data, 'last changed')}\n"
            f"- Status flags : {', '.join(initial_data.get('status') or []) or 'unknown'}\n"
            f"- Nameservers  : {find_nameservers(initial_data)}"
        )

    # Supplemental RDAP data (e.g. from additional queries or enriched sources)
    if supplemental_data:
        sections.append(
            "## Supplemental RDAP\n"
            f"- Registrant country : {find_registrant_country(supplemental_data)}\n"
            f"- Abuse contact      : {find_abuse_contact(supplemental_data)}"
        )

    # Reputation data (Google Safe Browsing)
    if reputation_data is not None:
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

    # --- Lexical ML ---
    if lexical_data:
        risk_score = lexical_data.get("risk_score", "N/A")
        risk_fmt = f"{risk_score:.4f}" if isinstance(risk_score, float) else str(risk_score)
        sections.append(
            "## Lexical ML Analysis\n"
            f"- Predicted label : {lexical_data.get('predicted_label', 'unknown')}\n"
            f"- Risk score      : {risk_fmt}  (0=benign, 1=malicious)\n"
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