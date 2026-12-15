"""Pydantic v2 schemas for structured inputs, intermediate state, and outputs.

Using Pydantic models guarantees validated structured output from LLMs
and keeps the JSON and Markdown brief strictly aligned.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ParsedRequest(BaseModel):
    """Normalized hiring request extracted from raw user input."""

    role: str = Field(default="", description="Target job title or role.")
    location: str = Field(default="", description="Normalized city, state, or region.")
    country: str = Field(
        default="",
        description="Adzuna 2-letter country code (e.g. 'in', 'us', 'gb', 'ca', 'au', 'de', 'sg').",
    )
    seniority: str | None = Field(default=None, description="Optional seniority level.")
    work_mode: Literal["remote", "hybrid", "onsite"] | None = Field(
        default=None, description="Optional work arrangement."
    )
    currency: str | None = Field(default=None, description="Requested output currency code.")
    max_days_old: int = Field(default=30, ge=1, le=90, description="Posting age window in days.")
    is_supported: bool = Field(
        default=True, description="False if the request is empty or targets an unsupported country."
    )
    unsupported_reason: str | None = Field(
        default=None, description="Human-readable explanation when is_supported is False."
    )


class Assessment(BaseModel):
    """Result of evaluating whether the hiring request is clear enough to search."""

    is_clear: bool = Field(description="True when role and location are specific enough to query.")
    ambiguities: list[str] = Field(
        default_factory=list,
        description="Short list of ambiguities found in the request.",
    )
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 targeted clarifying questions if is_clear is False.",
    )


class ClarificationQA(BaseModel):
    """A single clarifying question and the user's answer."""

    question: str
    answer: str


class SearchPlan(BaseModel):
    """Query plan used to fetch job postings from Adzuna."""

    title_variants: list[str] = Field(default_factory=list)
    location: str = ""
    country: str = ""
    max_days_old: int = 30
    target_count: int = 100


class JobPosting(BaseModel):
    """Normalized representation of a single job posting."""

    posting_id: str
    title: str
    company: str | None = None
    location: str | None = None
    description: str = ""
    created: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    url: str | None = None
    source: Literal["adzuna", "exa"] = "adzuna"


class BatchPostingResult(BaseModel):
    """Structured extraction for a single posting within a batch."""

    posting_id: str
    is_relevant: bool
    skills: list[str] = Field(default_factory=list)
    seniority: str | None = None
    work_mode: str | None = None


class BatchExtraction(BaseModel):
    """Structured output returned by the batch analysis LLM call."""

    results: list[BatchPostingResult] = Field(default_factory=list)


class Insight(BaseModel):
    """One evidence-backed finding in the market brief."""

    text: str
    dimension: Literal["demand", "compensation", "skills"]
    confidence: Literal["High", "Medium", "Low"]
    n_postings: int
    metric_id: str
    evidence_ids: list[str] = Field(default_factory=list)


class SalaryBand(BaseModel):
    """Annualized salary band computed from disclosed postings."""

    low: float
    high: float
    median: float
    currency: str
    period: str = "annual"


class Recommendations(BaseModel):
    """Actionable hiring recommendations derived from computed metrics."""

    job_title: str
    salary_band: SalaryBand | None = None
    top_skills: list[str] = Field(default_factory=list)
    skill_categories: list[str] = Field(default_factory=list)


class HiringOutlook(BaseModel):
    """Overall market difficulty rating with a one-line explanation."""

    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str


class RunNotes(BaseModel):
    """Audit trail of clarifications, counts, broadening, and caveats."""

    questions_and_answers: list[ClarificationQA] = Field(default_factory=list)
    postings_fetched: int = 0
    duplicates_removed: int = 0
    postings_analysed: int = 0
    salaries_disclosed: int = 0
    predicted_salaries_excluded: int = 0
    broadening_steps: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured market brief rendered to JSON and Markdown."""

    summary: str
    insights: list[Insight] = Field(default_factory=list)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
