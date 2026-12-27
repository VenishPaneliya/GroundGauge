"""Claim-level factual consistency evaluation for AI-generated answers."""

from groundgauge.errors import ExtractionError, GroundGaugeError, VerificationError
from groundgauge.schemas import (
    Claim,
    ClaimResult,
    ConsistencyMetrics,
    EvaluationInput,
    EvaluationResult,
    Evidence,
    Label,
    Passage,
    Span,
    Verdict,
    VerificationScores,
)

__version__ = "0.1.0.dev0"

__all__ = [
    "Claim",
    "ClaimResult",
    "ConsistencyMetrics",
    "EvaluationInput",
    "EvaluationResult",
    "Evidence",
    "ExtractionError",
    "GroundGaugeError",
    "Label",
    "Passage",
    "Span",
    "Verdict",
    "VerificationError",
    "VerificationScores",
    "__version__",
]
