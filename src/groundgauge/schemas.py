"""Data models for evaluation inputs and results.

All models are immutable and can be serialised with ``model_dump_json()``.
"""

from enum import StrEnum
from typing import Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    computed_field,
    field_validator,
    model_validator,
)


class Label(StrEnum):
    """How the context relates to a claim."""

    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class Verdict(StrEnum):
    """Response-level outcome."""

    CONSISTENT = "CONSISTENT"
    """Every claim is supported."""
    INCONSISTENT = "INCONSISTENT"
    """At least one claim is contradicted or lacks evidence."""
    UNDETERMINED = "UNDETERMINED"
    """There were no claims, or a check failed and no problem was found."""


class UndefinedReason(StrEnum):
    """Why a score has no value."""

    NO_CLAIMS = "no_claims"
    ALL_CHECKS_FAILED = "all_checks_failed"


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class EvaluationInput(_Model):
    """An answer to evaluate, and the context to check it against.

    ``context`` accepts one string or several documents. ``expected_answer`` and ``metadata`` are
    kept with the result but do not affect the score.
    """

    answer: str
    context: tuple[str, ...]
    question: str | None = None
    expected_answer: str | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("context", mode="before")
    @classmethod
    def _wrap_single_document(cls, value: Any) -> Any:
        return (value,) if isinstance(value, str) else value


class Span(_Model):
    """A half-open range of character positions, as in ``text[start:end]``."""

    start: int = Field(ge=0)
    end: int = Field(ge=0)

    @model_validator(mode="after")
    def _check_order(self) -> Self:
        if self.end < self.start:
            raise ValueError("span end must not be before its start")
        return self


class Sentence(_Model):
    """A sentence of the answer and its position."""

    text: str
    span: Span


class Claim(_Model):
    """A factual statement taken from the answer.

    ``span`` locates the part of the answer the claim came from. ``text`` can differ from that part
    when an extractor rewrites the claim to stand alone.
    """

    text: str = Field(min_length=1)
    span: Span
    sentence_index: int = Field(ge=0)


class Passage(_Model):
    """Part of a context document. ``span`` refers to positions in that document."""

    text: str
    document_index: int = Field(ge=0)
    span: Span


class VerificationScores(_Model):
    """A verifier's scores for one claim and one passage.

    Scores are between 0 and 1. They are not calibrated probabilities unless the verifier's
    documentation says so.
    """

    support: float = Field(ge=0, le=1)
    contradiction: float = Field(ge=0, le=1)
    neutral: float = Field(ge=0, le=1)


class Evidence(_Model):
    """A passage together with its scores for a claim."""

    passage: Passage
    scores: VerificationScores


class ClaimResult(_Model):
    """The outcome of checking one claim.

    Exactly one of ``label`` and ``error`` is set: a failed check never receives a label.
    """

    claim: Claim
    label: Label | None
    error: str | None = None
    supporting_evidence: tuple[Evidence, ...] = ()
    contradicting_evidence: tuple[Evidence, ...] = ()
    passages_checked: int = Field(ge=0)
    passages_total: int = Field(ge=0)
    explanation: str

    @property
    def conflicting_evidence(self) -> bool:
        """Whether some passages support the claim and others contradict it."""
        return bool(self.supporting_evidence and self.contradicting_evidence)

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if (self.label is None) == (self.error is None):
            raise ValueError("a claim result needs either a label or an error, but not both")
        if self.passages_checked > self.passages_total:
            raise ValueError("passages_checked cannot exceed passages_total")
        return self


class SentenceResult(_Model):
    """The worst label among a sentence's claims.

    ``label`` is ``None`` if the sentence has no claims, or if a check failed and no other claim in
    the sentence was contradicted or lacked evidence.
    """

    sentence: Sentence
    claim_indices: tuple[int, ...]
    label: Label | None


class ConsistencyMetrics(_Model):
    """Claim counts and the rates derived from them.

    A rate is ``None`` when its denominator is zero. Failed checks are left out of every rate except
    ``verification_coverage``.
    """

    supported: int = Field(ge=0)
    contradicted: int = Field(ge=0)
    insufficient_evidence: int = Field(ge=0)
    failed: int = Field(ge=0)
    claim_support_rate: float | None
    contradiction_rate: float | None
    insufficient_evidence_rate: float | None
    unsupported_claim_rate: float | None
    evidence_coverage: float | None
    verification_coverage: float | None


class RunMetadata(_Model):
    """What produced a result: the library version and each component's settings."""

    groundgauge_version: str
    components: dict[str, dict[str, JsonValue]]


class EvaluationResult(_Model):
    """The full, traceable result of evaluating one answer."""

    input: EvaluationInput
    score: float | None
    """Factual consistency score: the share of checked claims that are supported."""
    undefined_reason: UndefinedReason | None
    verdict: Verdict
    metrics: ConsistencyMetrics
    claims: tuple[ClaimResult, ...]
    sentences: tuple[SentenceResult, ...]
    warnings: tuple[str, ...]
    explanation: str
    metadata: RunMetadata


class BatchItem(_Model):
    """The outcome for one input of a batch: either a result or an error."""

    result: EvaluationResult | None = None
    error: str | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if (self.result is None) == (self.error is None):
            raise ValueError("a batch item needs either a result or an error, but not both")
        return self


class BatchResult(_Model):
    """Results for several inputs, in input order.

    Always report ``scored``, ``undefined`` and ``failed`` together with ``mean_score``: the mean
    covers only the scored inputs.
    """

    # The computed counts are part of the JSON, and must be ignored when it is loaded again.
    model_config = ConfigDict(extra="ignore")

    items: tuple[BatchItem, ...]

    @property
    def _scores(self) -> list[float]:
        return [
            item.result.score
            for item in self.items
            if item.result is not None and item.result.score is not None
        ]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def scored(self) -> int:
        """How many inputs received a score."""
        return len(self._scores)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def undefined(self) -> int:
        """How many inputs were evaluated but have no score, for example refusals."""
        return len(self.items) - self.scored - self.failed

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failed(self) -> int:
        """How many inputs could not be evaluated."""
        return sum(item.error is not None for item in self.items)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def mean_score(self) -> float | None:
        """The mean over scored inputs, giving each input equal weight."""
        return sum(self._scores) / self.scored if self.scored else None

    def __str__(self) -> str:
        """Summarise the batch, always including the counts."""
        mean = "undefined" if self.mean_score is None else f"{self.mean_score:.3f}"
        return (
            f"mean score {mean} over {self.scored} of {len(self.items)} inputs "
            f"({self.undefined} without a score, {self.failed} failed)"
        )
