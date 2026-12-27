"""Metric definitions.

With S supported, C contradicted and I insufficient-evidence claims, E failed checks and
N = S + C + I, every rate is a plain ratio of these counts. ``None`` in a sequence of labels stands
for a failed check.
"""

from collections import Counter
from collections.abc import Iterable

from groundgauge.schemas import ConsistencyMetrics, Label, UndefinedReason, Verdict


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def compute_metrics(labels: Iterable[Label | None]) -> ConsistencyMetrics:
    """Count claim labels and derive the rates."""
    counts = Counter(labels)
    supported = counts[Label.SUPPORTED]
    contradicted = counts[Label.CONTRADICTED]
    insufficient = counts[Label.INSUFFICIENT_EVIDENCE]
    failed = counts[None]
    checked = supported + contradicted + insufficient
    return ConsistencyMetrics(
        supported=supported,
        contradicted=contradicted,
        insufficient_evidence=insufficient,
        failed=failed,
        claim_support_rate=_ratio(supported, checked),
        contradiction_rate=_ratio(contradicted, checked),
        insufficient_evidence_rate=_ratio(insufficient, checked),
        unsupported_claim_rate=_ratio(contradicted + insufficient, checked),
        evidence_coverage=_ratio(supported + contradicted, checked),
        verification_coverage=_ratio(checked, checked + failed),
    )


def undefined_reason(metrics: ConsistencyMetrics) -> UndefinedReason | None:
    """Explain why the score has no value, or return ``None`` if it has one."""
    if metrics.claim_support_rate is not None:
        return None
    return UndefinedReason.ALL_CHECKS_FAILED if metrics.failed else UndefinedReason.NO_CLAIMS


def worst_label(labels: Iterable[Label | None]) -> Label | None:
    """Combine the labels of several claims into one.

    The order is contradicted, insufficient evidence, supported. The result is ``None`` when there
    are no labels, or when a failed check means that "supported" cannot be confirmed.
    """
    present = set(labels)
    for label in (Label.CONTRADICTED, Label.INSUFFICIENT_EVIDENCE):
        if label in present:
            return label
    return Label.SUPPORTED if present == {Label.SUPPORTED} else None


def response_verdict(labels: Iterable[Label | None]) -> Verdict:
    """Return the response-level outcome for a set of claim labels."""
    worst = worst_label(labels)
    if worst is None:
        return Verdict.UNDETERMINED
    return Verdict.CONSISTENT if worst is Label.SUPPORTED else Verdict.INCONSISTENT
