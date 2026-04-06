from pydantic import BaseModel, field_validator
import re

from core.sanitize import validate_domain

class AnalyzeRequest(BaseModel):
    domain: str

    @field_validator("domain")
    @classmethod
    def domain_must_be_valid(cls, v):
        validate_domain(v)  # This will raise ValueError if invalid
        return v

class AnalyzeResponse(BaseModel):
    domain: str
    score: float
    label: str
    explaination: str