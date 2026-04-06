from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class RequirementCategory(str, Enum):
    must_have = "must_have"
    nice_to_have = "nice_to_have"


class RequirementStatus(str, Enum):
    met = "met"
    partial = "partial"
    missing = "missing"


class ExtractedRequirement(BaseModel):
    requirement: str
    category: RequirementCategory


class RequirementAnalysis(BaseModel):
    requirement: str
    category: RequirementCategory
    status: RequirementStatus
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: Optional[str] = None
    suggestion: Optional[str] = None


class RewriteSuggestion(BaseModel):
    original_line: Optional[str] = None
    suggested_rewrite: str
    reason: str


class AnalysisResult(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    overall_score: int = Field(ge=0, le=100)
    summary: str
    requirements: list[RequirementAnalysis]
    skill_gaps: list[str]
    strengths: list[str]
    resume_suggestions: list[str]
    rewrite_suggestions: list[RewriteSuggestion]


class AnalysisRequest(BaseModel):
    job_description: str = Field(min_length=10)
    resume_text: Optional[str] = None


class AnalysisListItem(BaseModel):
    id: str
    timestamp: str
    overall_score: int
    summary: str


# --- Compare Multiple JDs models ---

class CompareJobInput(BaseModel):
    title: str
    url: Optional[str] = None
    description: Optional[str] = None


class CompareJobResult(BaseModel):
    job_title: str
    job_url: Optional[str] = None
    overall_score: int = Field(ge=0, le=100)
    summary: str
    top_gaps: list[str] = Field(default_factory=list)
    top_strengths: list[str] = Field(default_factory=list)
    error: Optional[str] = None


class CompareResult(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    resume_summary: str
    jobs: list[CompareJobResult] = Field(default_factory=list)


class CompareListItem(BaseModel):
    id: str
    timestamp: str
    resume_summary: str
    job_count: int
    top_score: int
