from collections.abc import Sequence

import pytest
from pydantic import ValidationError

from groundgauge import (
    Claim,
    EvaluationInput,
    EvaluationResult,
    Evaluator,
    ExtractionError,
    Label,
    Passage,
    Verdict,
    VerificationError,
    VerificationScores,
)
from groundgauge.evidence import LexicalRetriever, SentenceWindowSplitter
from groundgauge.schemas import BatchResult, Sentence, UndefinedReason
from groundgauge.verifiers import WordOverlapVerifier

SUPPORT = VerificationScores(support=1, contradiction=0, neutral=0)
CONTRADICT = VerificationScores(support=0, contradiction=1, neutral=0)
NEUTRAL = VerificationScores(support=0, contradiction=0, neutral=1)


class StubVerifier:
    """Decides from keywords, so that each test controls every label."""

    def __init__(self) -> None:
        self.calls = 0

    def verify(self, claim: Claim, passages: Sequence[Passage]) -> list[VerificationScores]:
        self.calls += 1
        if "unreachable" in claim.text:
            raise VerificationError("service unavailable")
        return [self._score(claim.text, passage.text) for passage in passages]

    def _score(self, claim: str, passage: str) -> VerificationScores:
        if "true" in claim and "yes" in passage:
            return SUPPORT
        if ("false" in claim and "yes" in passage) or ("true" in claim and "no" in passage):
            return CONTRADICT
        return NEUTRAL


def evaluate(
    answer: str, context: str | Sequence[str] = "The source says yes."
) -> EvaluationResult:
    return Evaluator(StubVerifier()).evaluate(answer=answer, context=context)


def test_mixed_answer_is_scored_and_traceable() -> None:
    answer = "One is true. Two is false. Three is odd."
    result = evaluate(answer)

    assert [claim.label for claim in result.claims] == [
        Label.SUPPORTED,
        Label.CONTRADICTED,
        Label.INSUFFICIENT_EVIDENCE,
    ]
    assert result.score == pytest.approx(1 / 3)
    assert result.verdict is Verdict.INCONSISTENT
    for item in result.claims:
        assert answer[item.claim.span.start : item.claim.span.end] == item.claim.text
    assert "The source says yes." in result.claims[0].explanation
    assert result.explanation.startswith("1 of 3 checked claims supported")


def test_unsupported_claims_never_count_as_supported() -> None:
    result = evaluate("Four is odd. Five is odd.")
    assert result.score == 0
    assert result.verdict is Verdict.INCONSISTENT


@pytest.mark.parametrize("answer", ["", "   ", "I don't know.", "Is it?"])
def test_answers_without_claims_have_no_score(answer: str) -> None:
    result = evaluate(answer)
    assert result.score is None
    assert result.undefined_reason is UndefinedReason.NO_CLAIMS
    assert result.verdict is Verdict.UNDETERMINED


@pytest.mark.parametrize("context", ["", [], ["", "  "]])
def test_missing_context_gives_insufficient_evidence_and_a_warning(
    context: str | list[str],
) -> None:
    verifier = StubVerifier()
    result = Evaluator(verifier).evaluate(answer="One is true.", context=context)

    assert result.claims[0].label is Label.INSUFFICIENT_EVIDENCE
    assert result.score == 0
    assert "context is empty" in result.warnings[0]
    assert verifier.calls == 0


def test_failed_checks_are_reported_and_left_out_of_the_score() -> None:
    result = evaluate("One is true. Two is unreachable.")

    assert result.score == 1
    assert result.verdict is Verdict.UNDETERMINED
    assert result.metrics.verification_coverage == 0.5
    assert result.claims[1].label is None
    assert result.claims[1].error == "VerificationError: service unavailable"
    assert result.sentences[1].label is None
    assert any("could not be checked: 1" in warning for warning in result.warnings)


def test_only_failed_checks_gives_no_score() -> None:
    result = evaluate("Two is unreachable.")
    assert result.score is None
    assert result.undefined_reason is UndefinedReason.ALL_CHECKS_FAILED


def test_unexpected_exceptions_are_not_hidden() -> None:
    class Broken:
        def verify(self, claim: Claim, passages: Sequence[Passage]) -> Sequence[VerificationScores]:
            raise RuntimeError("bug")

    with pytest.raises(RuntimeError, match="bug"):
        Evaluator(Broken()).evaluate(answer="One is true.", context="yes")


def test_wrong_number_of_scores_is_not_accepted() -> None:
    class Short:
        def verify(self, claim: Claim, passages: Sequence[Passage]) -> Sequence[VerificationScores]:
            return []

    with pytest.raises(ValueError, match="zip"):
        Evaluator(Short()).evaluate(answer="One is true.", context="Yes it is.")


def test_conflicting_documents_are_flagged() -> None:
    result = evaluate("One is true.", ["It says yes.", "It says no."])
    assert result.claims[0].conflicting_evidence
    assert "also evidence" in result.claims[0].explanation
    assert any("both for and against" in warning for warning in result.warnings)


def test_unchecked_passages_cause_a_warning() -> None:
    evaluator = Evaluator(
        StubVerifier(),
        splitter=SentenceWindowSplitter(1, 0),
        retriever=LexicalRetriever(max_passages=1),
    )
    result = evaluator.evaluate(answer="Five is odd.", context="Six is big. Ten is big.")
    assert (result.claims[0].passages_checked, result.claims[0].passages_total) == (1, 2)
    assert any("only part of the context" in warning for warning in result.warnings)


def test_result_survives_a_json_round_trip_and_records_settings() -> None:
    result = Evaluator(WordOverlapVerifier()).evaluate(
        question="q?",
        answer="Paris is big.",
        context="Paris is big.",
        expected_answer="yes",
        metadata={"run": 3},
    )
    assert EvaluationResult.model_validate_json(result.model_dump_json()) == result
    assert result.input.metadata == {"run": 3}
    assert result.metadata.components["retriever"]["max_passages"] == 32
    assert "WordOverlapVerifier" in str(result.metadata.components["verifier"]["type"])


def test_wrong_argument_types_are_rejected() -> None:
    with pytest.raises(ValidationError):
        evaluate(None)  # type: ignore[arg-type]


class FailingExtractor:
    def extract(self, sentences: Sequence[Sentence], question: str | None = None) -> list[Claim]:
        if question == "fail":
            raise ExtractionError("no luck")
        return [Claim(text="One is true.", span=sentences[0].span, sentence_index=0)]


def test_batch_reports_scored_undefined_and_failed_inputs() -> None:
    evaluator = Evaluator(StubVerifier(), extractor=FailingExtractor())
    inputs = [
        EvaluationInput(answer="A.", context=("yes",)),
        EvaluationInput(answer="A.", context=("yes",), question="fail"),
    ]
    batch = evaluator.evaluate_batch(inputs)
    assert batch.items[1].error == "ExtractionError: no luck"

    batch = BatchResult(items=(*batch.items, *plain_batch(["Is it?", "Two is false."]).items))
    assert (batch.scored, batch.undefined, batch.failed) == (2, 1, 1)
    assert batch.mean_score == pytest.approx(0.5)
    assert str(batch) == "mean score 0.500 over 2 of 4 inputs (1 without a score, 1 failed)"
    assert '"undefined":1' in batch.model_dump_json()
    assert BatchResult.model_validate_json(batch.model_dump_json()) == batch


def plain_batch(answers: list[str]) -> BatchResult:
    inputs = [EvaluationInput(answer=answer, context=("yes",)) for answer in answers]
    return Evaluator(StubVerifier()).evaluate_batch(inputs)


@pytest.mark.parametrize("answers", [[], ["Is it?"]])
def test_batch_without_scores_has_no_mean(answers: list[str]) -> None:
    assert plain_batch(answers).mean_score is None
