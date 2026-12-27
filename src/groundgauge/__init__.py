"""Claim-level factual consistency evaluation for AI-generated answers."""

from groundgauge.decision import Thresholds
from groundgauge.errors import (
    ExtractionError,
    GroundGaugeError,
    MissingDependencyError,
    VerificationError,
)
from groundgauge.evaluator import Evaluator
from groundgauge.schemas import (
    BatchItem,
    BatchResult,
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
    "BatchItem",
    "BatchResult",
    "Claim",
    "ClaimResult",
    "ConsistencyMetrics",
    "EvaluationInput",
    "EvaluationResult",
    "Evaluator",
    "Evidence",
    "ExtractionError",
    "GroundGaugeError",
    "Label",
    "MissingDependencyError",
    "Passage",
    "Span",
    "Thresholds",
    "Verdict",
    "VerificationError",
    "VerificationScores",
    "__version__",
]
