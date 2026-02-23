from __future__ import annotations
from typing import Any, Dict, Optional
from dataclasses import dataclass
from transformers import AutoTokenizer, AutoModel

import os
import json
import numpy as np
import torch
import joblib
import re
from urllib.parse import urlparse

MODEL_NAME = "amahdaouy/DomURLs_BERT"

_DOMAIN_RE = re.compile(
    r"^(?=.{1,253}$)(?!-)[a-z0-9-]{1,63}(?<!-)(\.(?!-)[a-z0-9-]{1,63}(?<!-))+$"
)

def normalize_domain(value) -> str:
    if value is None:
        return ""

    # Handle floats/ints cleanly (0, -1, NaN)
    if isinstance(value, (int, float)):
        return ""

    s = str(value).strip().lower()
    if not s or s in {"nan", "none", "null", "-1", "0"}:
        return ""

    # Strip bytes-literal wrapper: b'example.com.'
    if s.startswith("b'") and s.endswith("'"):
        s = s[2:-1]

    # If a URL sneaks in, extract hostname
    if "://" in s:
        s = urlparse(s).hostname or ""

    # Remove surrounding quotes/brackets leftovers
    s = s.strip(" '\"[](){}")

    # Remove trailing dot (FQDN)
    s = s.rstrip(".")

    # Optional: drop leading www.
    if s.startswith("www."):
        s = s[4:]

    # Must contain a dot and only valid chars
    if "." not in s:
        return ""

    if not _DOMAIN_RE.match(s):
        return ""

    return s

class DomainEncoder:
    def __init__(
        self, 
        model_name: str = MODEL_NAME, 
        *,
        token: Optional[str] = None,
        device: Optional[str] = None,
        max_length: int = 128
    ):
        self.model_name = model_name
        self.max_length = max_length

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
        self.model = AutoModel.from_pretrained(model_name, token=token)
        self.model.to(self.device)
        self.model.eval()

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        inputs = self.tokenizer(
            texts, 
            return_tensors="pt", 
            truncation=True, 
            padding=True, 
            max_length=self.max_length
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            out = self.model(**inputs)
            cls = out.last_hidden_state[:, 0, :]

        return cls.detach().cpu().numpy()

@dataclass
class LexicalResult:
    domain: str
    predicted_label: str
    probabilities: Dict[str, float]
    risk_score: float
    model_name: str
    model_version: str


class LexicalClient:
    def __init__(
        self, 
        encoder: DomainEncoder,
        classifier_path: str,
        *,
        metadata_path: Optional[str] = None,
    ):
        self.encoder = encoder

        if not os.path.exists(classifier_path):
            raise FileNotFoundError(f"Classifier file not found: {classifier_path}")
        self.clf = joblib.load(classifier_path)

        self.metadata: dict[str, Any] = {}
        if metadata_path:
            if not os.path.exists(metadata_path):
                raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
            with open(metadata_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)


    def score_domain(self, domain: str) -> LexicalResult:
        d = normalize_domain(domain)
        if not d:
            raise ValueError(f"Invalid domain after normalization: {domain!r}")

        embedding = self.encoder.embed_batch([d])

        proba = self.clf.predict_proba(embedding)[0]
        classes = [str(c) for c in self.clf.classes_]
        probs = {cls: float(p) for cls, p in zip(classes, proba)}

        pred = classes[int(np.argmax(proba))]

        risk = 1.0 - probs.get("benign", 0.0)
        risk = float(max(0.0, min(1.0, risk)))

        return LexicalResult(
            domain = d,
            predicted_label = pred,
            probabilities = probs,
            risk_score = risk,
            model_name = self.encoder.model_name,
            model_version = str(self.metadata.get("model_version", "unknown"))
        )