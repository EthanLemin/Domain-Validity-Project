from __future__ import annotations

import json
import re

from llm.schema import ScoringResult


def parse_response(domain: str, model: str, raw: str) -> ScoringResult:
    """
    Extract a ScoringResult from the model's raw text output.

    Strategy:
      1. Find the first JSON object anywhere in the response (handles
         models that add preamble text before the JSON block).
      2. Validate and clamp the score to [0, 100].
      3. Normalise the label string; derive it from the score if unrecognised.
      4. Fall back gracefully if no valid JSON is found — never raises.
    """
    json_match = re.search(r"\{.*?\}", raw, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group())
            score = max(0, min(100, int(data.get("score", 50))))
            label = _normalise_label(str(data.get("label", "")), score)
            explanation = str(data.get("explanation", raw.strip()))
            return ScoringResult(
                domain=domain,
                score=score,
                label=label,
                explanation=explanation,
                model=model,
            )
        except (json.JSONDecodeError, ValueError):
            pass

    # Fallback — raw output couldn't be parsed
    return ScoringResult(
        domain=domain,
        score=50,
        label="Medium",
        explanation=f"[Parse error — raw model output]: {raw.strip()[:500]}",
        model=model,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _normalise_label(raw_label: str, score: int) -> str:
    """
    Map a raw label string to a canonical value.
    Falls back to a score-derived label if the string is unrecognised.
    """
    canonical = {
        "low": "Low",
        "medium": "Medium",
        "high": "High",
        "critical": "Critical",
    }
    result = canonical.get(raw_label.strip().lower())
    if result:
        return result
    if score < 25:
        return "Low"
    if score < 50:
        return "Medium"
    if score < 75:
        return "High"
    return "Critical"