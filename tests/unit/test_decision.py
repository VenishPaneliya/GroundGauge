import pytest
from pydantic import ValidationError

from groundgauge import Evidence, Label, Passage, Span, Thresholds, VerificationScores
from groundgauge.decision import decide


def evidence(support: float, contradiction: float) -> Evidence:
    return Evidence(
        passage=Passage(text="p", document_index=0, span=Span(start=0, end=1)),
        scores=VerificationScores(support=support, contradiction=contradiction, neutral=0),
    )


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ([], Label.INSUFFICIENT_EVIDENCE),
        ([(0.4, 0.4)], Label.INSUFFICIENT_EVIDENCE),
        ([(0.5, 0.0)], Label.SUPPORTED),
        ([(0.1, 0.1), (0.0, 0.9)], Label.CONTRADICTED),
        ([(0.9, 0.0), (0.0, 0.7)], Label.SUPPORTED),
        ([(0.7, 0.0), (0.0, 0.9)], Label.CONTRADICTED),
        ([(0.8, 0.0), (0.0, 0.8)], Label.CONTRADICTED),
    ],
)
def test_label_follows_the_strongest_evidence(
    scores: list[tuple[float, float]], expected: Label
) -> None:
    assert decide([evidence(*pair) for pair in scores], Thresholds()).label is expected


def test_both_sides_of_a_conflict_are_returned_strongest_first() -> None:
    weak, strong, against = evidence(0.6, 0), evidence(0.9, 0), evidence(0, 0.7)
    decision = decide([weak, against, strong], Thresholds())
    assert decision.supporting == (strong, weak)
    assert decision.contradicting == (against,)


def test_thresholds_can_be_changed() -> None:
    assert decide([evidence(0.6, 0)], Thresholds(support=0.7)).label is Label.INSUFFICIENT_EVIDENCE


def test_a_zero_threshold_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Thresholds(support=0)
