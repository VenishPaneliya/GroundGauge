import pytest
from pydantic import ValidationError

from groundgauge import Claim, ClaimResult, EvaluationInput, Label, Span, VerificationScores

CLAIM = Claim(text="Paris is a city.", span=Span(start=0, end=16), sentence_index=0)


def test_single_context_string_becomes_one_document() -> None:
    assert EvaluationInput(answer="a", context="one").context == ("one",)


def test_several_documents_are_kept_apart() -> None:
    assert EvaluationInput(answer="a", context=["one", "two"]).context == ("one", "two")


@pytest.mark.parametrize(
    "fields",
    [
        {"answer": None, "context": "c"},
        {"answer": "a", "context": None},
        {"answer": "a", "context": [1]},
        {"answer": "a", "context": "c", "contxt": "typo"},
    ],
)
def test_malformed_input_is_rejected(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        EvaluationInput.model_validate(fields)


def test_span_cannot_end_before_it_starts() -> None:
    with pytest.raises(ValidationError, match="span end"):
        Span(start=5, end=4)


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan")])
def test_scores_outside_the_unit_interval_are_rejected(value: float) -> None:
    with pytest.raises(ValidationError):
        VerificationScores(support=value, contradiction=0, neutral=0)


@pytest.mark.parametrize(("label", "error"), [(None, None), (Label.SUPPORTED, "timeout")])
def test_claim_result_has_either_a_label_or_an_error(
    label: Label | None, error: str | None
) -> None:
    with pytest.raises(ValidationError, match="either a label or an error"):
        ClaimResult(
            claim=CLAIM,
            label=label,
            error=error,
            passages_checked=1,
            passages_total=1,
            explanation="",
        )


def test_claim_result_survives_a_json_round_trip() -> None:
    result = ClaimResult(
        claim=CLAIM,
        label=Label.INSUFFICIENT_EVIDENCE,
        passages_checked=1,
        passages_total=2,
        explanation="None.",
    )
    assert ClaimResult.model_validate_json(result.model_dump_json()) == result
