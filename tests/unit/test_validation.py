from collections.abc import Sequence

import pytest

from groundgauge import Claim, Evaluator, Label, Passage, VerificationError, VerificationScores
from groundgauge.validation import (
    AgreementReport,
    LabelledClaim,
    _t95,
    clustered_proportion,
    compare_labels,
    validate,
)

S, C, N = Label.SUPPORTED, Label.CONTRADICTED, Label.INSUFFICIENT_EVIDENCE


def test_figures_match_a_hand_worked_example() -> None:
    human = [S, S, S, S, C, C, C, N, N, N]
    predicted = [S, S, S, N, C, C, S, C, N, None]
    report = compare_labels(predicted, human)

    assert (report.compared, report.failed) == (9, 1)
    assert report.confusion[C] == {S: 1, C: 2, N: 0}
    assert report.accuracy.value == pytest.approx(6 / 9)
    assert report.majority_baseline == pytest.approx(4 / 9)
    assert report.labels[C].precision.value == pytest.approx(2 / 3)
    assert report.labels[S].recall.value == pytest.approx(3 / 4)
    assert report.labels[N].f1 == pytest.approx(1 / 2)
    assert report.macro_f1 == pytest.approx((3 / 4 + 2 / 3 + 1 / 2) / 3)
    assert report.problems.precision.value == pytest.approx(4 / 5)
    assert report.problems.recall.value == pytest.approx(4 / 5)
    assert report.problems.false_positive_rate.value == pytest.approx(1 / 4)
    assert report.problems.false_negative_rate.value == pytest.approx(1 / 5)


def test_nothing_to_compare_gives_undefined_figures() -> None:
    report = compare_labels([None], [S])
    assert report.accuracy.value is None
    assert report.macro_f1 is None
    assert report.majority_baseline is None
    assert "undefined" in str(report)


def test_a_label_people_used_but_the_evaluator_never_gave_lowers_macro_f1() -> None:
    report = compare_labels([S, S], [S, C])
    assert report.labels[C].f1 == 0
    assert report.labels[C].precision.value is None
    assert report.macro_f1 == pytest.approx((2 / 3 + 0) / 2)


def test_different_lengths_are_rejected() -> None:
    with pytest.raises(ValueError, match="same length"):
        compare_labels([S], [S, S])


def test_independent_cases_use_the_wilson_interval() -> None:
    result = clustered_proportion([(1, 1)] * 16 + [(0, 1)] * 4)
    assert result.low == pytest.approx(0.584, abs=0.001)
    assert result.high == pytest.approx(0.919, abs=0.001)


@pytest.mark.parametrize(
    ("degrees", "expected"), [(1, 12.706), (3, 3.182), (5, 2.571), (10, 2.228)]
)
def test_t_values_match_published_tables(degrees: int, expected: float) -> None:
    assert _t95(degrees) == pytest.approx(expected, rel=0.0015)


def test_perfect_agreement_on_few_cases_still_has_a_wide_interval() -> None:
    result = clustered_proportion([(1, 1)] * 5)
    assert result.high == 1
    assert result.low == pytest.approx(0.566, abs=0.001)


def test_related_cases_give_wider_intervals() -> None:
    independent = clustered_proportion([(1, 1)] * 20 + [(0, 1)] * 20)
    related = clustered_proportion([(10, 10)] * 2 + [(0, 10)] * 2)
    repeated = clustered_proportion([(10, 10)] * 2)

    assert independent.low is not None
    assert related.low is not None
    assert related.low < independent.low
    assert repeated.low == clustered_proportion([(1, 1)] * 2).low


class KeywordVerifier:
    def verify(self, claim: Claim, passages: Sequence[Passage]) -> list[VerificationScores]:
        if "broken" in claim.text:
            raise VerificationError("down")
        support = float("yes" in claim.text)
        return [VerificationScores(support=support, contradiction=0, neutral=1 - support)] * len(
            passages
        )


def test_validate_checks_claims_as_written() -> None:
    examples = [
        LabelledClaim(claim="Is this split? It is yes.", context="Text.", label=S, group="a"),
        LabelledClaim(claim="no", context=("Text.", "More."), label=C, group="a"),
        LabelledClaim(claim="broken", context="Text.", label=S),
    ]
    report = validate(Evaluator(KeywordVerifier()), examples)

    assert (report.compared, report.failed) == (2, 1)
    assert report.confusion[C][N] == 1
    assert report.problems.recall.value == 1
    assert AgreementReport.model_validate_json(report.model_dump_json()) == report
