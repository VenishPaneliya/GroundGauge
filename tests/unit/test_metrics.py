import pytest

from groundgauge import Label, Verdict
from groundgauge.metrics import compute_metrics, response_verdict, undefined_reason, worst_label
from groundgauge.schemas import UndefinedReason

S, C, N = Label.SUPPORTED, Label.CONTRADICTED, Label.INSUFFICIENT_EVIDENCE


def test_rates_follow_their_definitions() -> None:
    metrics = compute_metrics([S, S, S, C, N, None, None])

    assert (metrics.supported, metrics.contradicted) == (3, 1)
    assert (metrics.insufficient_evidence, metrics.failed) == (1, 2)
    assert metrics.claim_support_rate == pytest.approx(3 / 5)
    assert metrics.contradiction_rate == pytest.approx(1 / 5)
    assert metrics.insufficient_evidence_rate == pytest.approx(1 / 5)
    assert metrics.unsupported_claim_rate == pytest.approx(2 / 5)
    assert metrics.evidence_coverage == pytest.approx(4 / 5)
    assert metrics.verification_coverage == pytest.approx(5 / 7)


def test_no_claims_gives_no_rates_rather_than_zero_or_one() -> None:
    metrics = compute_metrics([])

    assert metrics.claim_support_rate is None
    assert metrics.contradiction_rate is None
    assert metrics.verification_coverage is None
    assert undefined_reason(metrics) is UndefinedReason.NO_CLAIMS


def test_only_failed_checks_gives_no_score_but_reports_zero_coverage() -> None:
    metrics = compute_metrics([None, None])

    assert metrics.claim_support_rate is None
    assert metrics.verification_coverage == 0
    assert undefined_reason(metrics) is UndefinedReason.ALL_CHECKS_FAILED


def test_defined_score_has_no_undefined_reason() -> None:
    assert undefined_reason(compute_metrics([N])) is None


@pytest.mark.parametrize(
    ("labels", "label", "verdict"),
    [
        ([S, S], S, Verdict.CONSISTENT),
        ([S, N], N, Verdict.INCONSISTENT),
        ([S, N, C], C, Verdict.INCONSISTENT),
        ([S, None], None, Verdict.UNDETERMINED),
        ([C, None], C, Verdict.INCONSISTENT),
        ([None], None, Verdict.UNDETERMINED),
        ([], None, Verdict.UNDETERMINED),
    ],
)
def test_labels_combine_to_the_worst_known_outcome(
    labels: list[Label | None], label: Label | None, verdict: Verdict
) -> None:
    assert worst_label(labels) is label
    assert response_verdict(labels) is verdict
