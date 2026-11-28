"""Typed data contracts shared by every module.

Conventions
- All percentages are stored on a 0-100 scale and end in `_pct`.
- KPI keys are dotted lowercase strings, e.g. `rating.average`, `aspect.battery.negative_pct`.
- `review_text` is ALWAYS the cleaned, PII-redacted text. Only this field may reach the LLM layer.
- Changing a field name here means updating docs/ARCHITECTURE.md and the tests.
"""
from __future__ import annotations

import re
from datetime import date, datetime
from enum import Enum
from typing import Dict, List, Literal, Optional, Tuple, Union

from pydantic import BaseModel, Field, field_validator, model_validator

KPI_KEY_PATTERN = re.compile(r"^[a-z0-9_]+(\.[a-z0-9_]+)*$")
EVIDENCE_ID_PATTERN = re.compile(r"^EV\d{4,}$")


class Sentiment(str, Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"
    UNKNOWN = "unknown"


class ProcessingStatus(str, Enum):
    VALID = "valid"
    INVALID = "invalid"
    DUPLICATE = "duplicate"
    PROCESSED = "processed"
    SKIPPED = "skipped"


class Quadrant(str, Enum):
    FIX_FIRST = "fix_first"                # frequent AND high negative share
    MONITOR = "monitor"                    # infrequent BUT high negative share
    PROTECT_STRENGTH = "protect_strength"  # frequent AND low negative share
    LOW_PRIORITY = "low_priority"          # infrequent AND low negative share


# --------------------------------------------------------------------------- reviews
class ReviewRecord(BaseModel):
    """One normalized review. Deliberately permissive: validator.py decides validity
    and records the outcome in `processing_status` / `status_reason`."""

    review_id: str
    review_text: Optional[str] = None            # cleaned + PII-redacted
    review_text_original: Optional[str] = None   # never sent to LLM, never logged above DEBUG
    rating: Optional[float] = None
    product_id: Optional[str] = None
    product_name: Optional[str] = None
    review_date: Optional[date] = None
    language: Optional[str] = None               # ISO 639-1 guess, e.g. "en"
    sentiment: Sentiment = Sentiment.UNKNOWN
    sentiment_confidence: Optional[float] = Field(default=None, ge=0, le=1)
    processing_status: ProcessingStatus = ProcessingStatus.VALID
    status_reason: Optional[str] = None


# --------------------------------------------------------------------------- KPI store
class KPIValue(BaseModel):
    key: str
    label: str
    value: Union[int, float, str]
    unit: Literal["count", "percent", "rating", "text"] = "count"
    n: Optional[int] = None            # sample size / denominator behind the value
    ci_low: Optional[float] = None     # same unit as value
    ci_high: Optional[float] = None

    @field_validator("key")
    @classmethod
    def _key_ok(cls, v: str) -> str:
        if not KPI_KEY_PATTERN.match(v):
            raise ValueError(f"invalid KPI key: {v!r}")
        return v

    def display(self) -> str:
        """Single source of truth for how a KPI is shown to users and substituted into text."""
        if self.unit == "percent":
            return f"{float(self.value):.1f}%"
        if self.unit == "rating":
            return f"{float(self.value):.2f}"
        if self.unit == "count":
            return f"{int(self.value):,}"
        return str(self.value)


class KPIStore(BaseModel):
    """The source of truth for every number in the report."""

    values: Dict[str, KPIValue] = Field(default_factory=dict)

    def add(self, kpi: KPIValue) -> None:
        if kpi.key in self.values:
            raise ValueError(f"duplicate KPI key: {kpi.key}")
        self.values[kpi.key] = kpi

    def has(self, key: str) -> bool:
        return key in self.values

    def get(self, key: str) -> KPIValue:
        if key not in self.values:
            raise KeyError(f"unknown KPI key: {key!r}")
        return self.values[key]

    def display(self, key: str) -> str:
        return self.get(key).display()

    def catalog(self) -> List[Dict[str, str]]:
        """Compact list for prompts: the LLM sees keys, labels and display values."""
        return [{"key": k, "label": v.label, "value": v.display()} for k, v in sorted(self.values.items())]


# --------------------------------------------------------------------------- aspects
class AspectStat(BaseModel):
    aspect_id: str
    label: str
    mentions: int = Field(ge=0)                  # reviews mentioning the aspect (each review counted once)
    positive: int = Field(ge=0)
    neutral: int = Field(ge=0)
    negative: int = Field(ge=0)
    mention_pct: float                           # mentions / accepted reviews * 100
    positive_pct: float                          # share of this aspect's mentions
    neutral_pct: float
    negative_pct: float
    negative_ci_low: Optional[float] = None      # Wilson 95% interval on negative_pct
    negative_ci_high: Optional[float] = None
    priority_pct: float                          # negative mentions / accepted reviews * 100
    avg_rating_with: Optional[float] = None      # mean rating of reviews mentioning the aspect
    avg_rating_without: Optional[float] = None
    rating_impact: Optional[float] = None        # with - without. ASSOCIATION, NOT CAUSATION
    low_support: bool = False                    # below the minimum-support rule
    quadrant: Optional[Quadrant] = None          # None when low_support
    example_evidence_ids: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _counts_consistent(self) -> "AspectStat":
        if self.positive + self.neutral + self.negative != self.mentions:
            raise ValueError("positive + neutral + negative must equal mentions")
        return self


# --------------------------------------------------------------------------- evidence
class EvidenceItem(BaseModel):
    """A traceable example. Every claim in the report cites these by `evidence_id`."""

    evidence_id: str
    review_id: str
    aspect_id: Optional[str] = None
    polarity: Optional[Sentiment] = None
    rating: Optional[float] = None
    snippet: str                                 # redacted; the clause/sentence that matched

    @field_validator("evidence_id")
    @classmethod
    def _id_ok(cls, v: str) -> str:
        if not EVIDENCE_ID_PATTERN.match(v):
            raise ValueError(f"evidence_id must look like EV0001, got {v!r}")
        return v


class DatasetSummary(BaseModel):
    total_rows: int
    accepted_rows: int
    excluded_rows: int
    duplicate_rows: int = 0
    excluded_reasons: Dict[str, int] = Field(default_factory=dict)
    language_counts: Dict[str, int] = Field(default_factory=dict)
    pii_redactions: Dict[str, int] = Field(default_factory=dict)
    date_range: Optional[Tuple[date, date]] = None
    warnings: List[str] = Field(default_factory=list)


class BusinessContext(BaseModel):
    product_name: Optional[str] = None
    category: Optional[str] = None
    report_type: Literal["executive", "product_team", "support_team"] = "executive"


class MethodNotes(BaseModel):
    """Feeds the methodology section. Sentiment labels must NEVER be derived from star ratings."""

    sentiment_backend: str
    sentiment_model: str
    sentiment_labels_source: str = "pretrained model applied to review text only"
    aspect_method: str = "keyword lexicon + clause-level sentiment"
    min_support: int
    ci_method: str = "Wilson 95%"
    llm_disclosure: Optional[str] = None


class EvidencePayload(BaseModel):
    """Compact object handed to the LLM layer. Never contains raw (unredacted) text."""

    dataset_summary: DatasetSummary
    kpis: KPIStore
    aspects: List[AspectStat]
    evidence_items: List[EvidenceItem]
    business_context: BusinessContext = Field(default_factory=BusinessContext)
    method_notes: MethodNotes

    @model_validator(mode="after")
    def _traceability_ok(self) -> "EvidencePayload":
        ids = [e.evidence_id for e in self.evidence_items]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate evidence_id values")
        known = set(ids)
        for a in self.aspects:
            missing = [i for i in a.example_evidence_ids if i not in known]
            if missing:
                raise ValueError(f"aspect {a.aspect_id} cites unknown evidence ids: {missing}")
        return self

    def evidence_id_set(self) -> set:
        return {e.evidence_id for e in self.evidence_items}


# --------------------------------------------------------------------------- reproducibility
class RunManifest(BaseModel):
    run_id: str
    created_at: datetime
    dataset_sha256: str
    row_count: int
    column_mapping: Dict[str, str]
    filters: Dict[str, str] = Field(default_factory=dict)
    sentiment_backend: str
    sentiment_model: str
    llm_provider: str
    llm_model: str
    prompt_version: str
    thresholds: Dict[str, float] = Field(default_factory=dict)
    seeds: Dict[str, int] = Field(default_factory=dict)
    package_versions: Dict[str, str] = Field(default_factory=dict)
