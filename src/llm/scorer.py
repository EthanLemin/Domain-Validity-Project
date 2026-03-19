from __future__ import annotations

from dataclasses import asdict, fields
from typing import Any, Optional

import ollama

from llm.schema import ScoringResult
from llm.parser import parse_response
from llm.prompt import SYSTEM_PROMPT, build_user_prompt


class OllamaScorer:
    """
    Scores a domain's risk by sending structured intelligence data to a
    local Ollama instance and parsing the model's JSON response.

    Args:
        model:    Ollama model tag — e.g. "llama3", "mistral", "gemma3".
        base_url: Base URL of the local Ollama instance
                  (default: http://localhost:11434).
    """

    DEFAULT_BASE_URL = "http://localhost:11434"

    def __init__(
        self,
        model: str = "llama3",
        base_url: str = DEFAULT_BASE_URL,
    ) -> None:
        self.model = model
        self.client = ollama.Client(host=base_url)

    def score(
        self,
        domain: str,
        *,
        initial_data: Optional[dict[str, Any]] = None,
        supplemental_data: Optional[dict[str, Any]] = None,
        reputation_data: Optional[dict[str, Any]] = None,
        lexical_data: Optional[dict[str, Any]] = None,
    ) -> ScoringResult:
        """
        Build prompts from available intelligence and return a ScoringResult.

        All data arguments are optional — pass whatever the pipeline collected.
        LexicalResult dataclasses are automatically converted to dicts.
        """
        user_prompt = build_user_prompt(
            domain,
            initial_data=initial_data,
            supplemental_data=supplemental_data,
            reputation_data=reputation_data,
            lexical_data=_to_dict(lexical_data),
        )

        raw = self._generate(user_prompt)
        return parse_response(domain, self.model, raw)

    def _generate(self, user_prompt: str) -> str:
        """Send the system + user prompt to Ollama and return the raw text."""
        try:
            response = self.client.generate(
                model=self.model,
                system=SYSTEM_PROMPT,
                prompt=user_prompt,
                options={
                    "temperature": 0.1,  # low temp → deterministic scoring
                    "num_predict": 512,
                },
            )
            return response.response
        except ollama.ResponseError as e:
            raise RuntimeError(
                f"Ollama model error (model='{self.model}'): {e.error}"
            ) from e
        except Exception as e:
            raise RuntimeError(f"Ollama request failed: {e}") from e


def _to_dict(obj: Any) -> Optional[dict]:
    """Convert a dataclass (e.g. LexicalResult) to a plain dict if needed."""
    if obj is None or isinstance(obj, dict):
        return obj
    try:
        fields(obj)       # raises TypeError if not a dataclass
        return asdict(obj)
    except TypeError:
        return vars(obj) if hasattr(obj, "__dict__") else None