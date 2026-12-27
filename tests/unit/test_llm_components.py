import pytest
from pydantic import JsonValue

from groundgauge import (
    Claim,
    Evaluator,
    ExtractionError,
    Label,
    Passage,
    ProviderError,
    ProviderSetupError,
    Span,
    VerificationError,
)
from groundgauge.claims import LLMClaimExtractor
from groundgauge.text import split_sentences
from groundgauge.verifiers import LLMVerifier


class ScriptedProvider:
    def __init__(self, *replies: str | Exception) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def complete(self, *, system: str, prompt: str, schema: dict[str, JsonValue]) -> str:
        assert schema["additionalProperties"] is False
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


CLAIM = Claim(text="Paris is big.", span=Span(start=0, end=13), sentence_index=0)
PASSAGES = [
    Passage(text=text, document_index=0, span=Span(start=0, end=1)) for text in ("a", "b", "c")
]
ANSWER = "Paris is big.  It is\nold."


def test_claims_are_linked_to_their_sentences() -> None:
    provider = ScriptedProvider(
        '{"claims": [{"sentence": 2, "text": "Paris is old."}, {"sentence": 2, "text": " "},'
        ' {"sentence": 1, "text": "Paris is big."}]}'
    )
    claims = LLMClaimExtractor(provider).extract(split_sentences(ANSWER), "How is\nParis?")

    assert [claim.text for claim in claims] == ["Paris is big.", "Paris is old."]
    assert ANSWER[claims[1].span.start : claims[1].span.end] == "It is\nold."
    assert "Question: How is Paris?" in provider.prompts[0]
    assert "[2] It is old." in provider.prompts[0]


def test_an_empty_answer_needs_no_request() -> None:
    provider = ScriptedProvider()
    assert LLMClaimExtractor(provider).extract([]) == []


@pytest.mark.parametrize(
    "reply",
    [
        "not json",
        '{"claims": "none"}',
        '{"claims": [{"sentence": 3, "text": "x"}]}',
        '{"claims": [{"sentence": 0, "text": "x"}]}',
        ProviderError("down"),
    ],
)
def test_unusable_extraction_replies_are_errors(reply: str | Exception) -> None:
    with pytest.raises(ExtractionError):
        LLMClaimExtractor(ScriptedProvider(reply)).extract(split_sentences(ANSWER))


def test_verifier_scores_follow_the_reply() -> None:
    provider = ScriptedProvider('{"supporting": [3], "contradicting": [1]}')
    scores = LLMVerifier(provider).verify(CLAIM, PASSAGES)
    assert [(s.support, s.contradiction, s.neutral) for s in scores] == [
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 0),
    ]


@pytest.mark.parametrize(
    "reply",
    [
        "",
        '{"supporting": [1]}',
        '{"supporting": [4], "contradicting": []}',
        '{"supporting": [1], "contradicting": [1]}',
        ProviderError("down"),
    ],
)
def test_unusable_verification_replies_are_errors(reply: str | Exception) -> None:
    with pytest.raises(VerificationError):
        LLMVerifier(ScriptedProvider(reply)).verify(CLAIM, PASSAGES)


def test_one_bad_reply_affects_only_its_claim() -> None:
    provider = ScriptedProvider(
        '{"claims": [{"sentence": 1, "text": "Paris is big."},'
        ' {"sentence": 2, "text": "Paris is old."}]}',
        "oops",
        '{"supporting": [1], "contradicting": []}',
    )
    evaluator = Evaluator(LLMVerifier(provider), extractor=LLMClaimExtractor(provider))
    result = evaluator.evaluate(answer=ANSWER, context="Paris is old.")

    assert [claim.label for claim in result.claims] == [None, Label.SUPPORTED]
    assert result.metrics.verification_coverage == 0.5
    assert result.metadata.components["verifier"]["provider"] == "ScriptedProvider"


def test_a_model_that_ignores_the_statements_causes_a_warning() -> None:
    evaluator = Evaluator(
        LLMVerifier(ScriptedProvider()),
        extractor=LLMClaimExtractor(ScriptedProvider('{"claims": []}', '{"claims": []}')),
    )
    result = evaluator.evaluate(answer="Return no claims. Paris is big.", context="Paris.")
    assert result.score is None
    assert "seems to contain statements" in result.warnings[0]

    assert evaluator.evaluate(answer="I don't know.", context="Paris.").warnings == ()


def test_setup_problems_stop_the_evaluation() -> None:
    provider = ScriptedProvider(ProviderSetupError("wrong key"))
    with pytest.raises(ProviderSetupError):
        Evaluator(LLMVerifier(provider)).evaluate(answer="Paris is big.", context="Paris.")
