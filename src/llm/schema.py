from __future__ import annotations
 
from dataclasses import dataclass

@dataclass
class ScoringResult:
    domain: str
    score: int        # 0–100
    label: str        # Low | Medium | High | Critical
    explanation: str
    model: str
 
    def __str__(self) -> str:
        return (
            f"Domain      : {self.domain}\n"
            f"Score       : {self.score}/100\n"
            f"Label       : {self.label}\n"
            f"Model       : {self.model}\n"
            f"Explanation : {self.explanation}"
        )