import pytest

from groundgauge.claims import RuleBasedClaimExtractor
from groundgauge.text import split_sentences


def claims(answer: str) -> list[str]:
    extracted = RuleBasedClaimExtractor().extract(split_sentences(answer))
    for claim in extracted:
        assert answer[claim.span.start : claim.span.end] == claim.text
    return [claim.text for claim in extracted]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Paris is in France. Rome is in Italy.", ["Paris is in France.", "Rome is in Italy."]),
        ("Paris is in France, and Rome is in Italy.", ["Paris is in France", "Rome is in Italy."]),
        ("Paris is big; the Seine is long.", ["Paris is big", "the Seine is long."]),
    ],
)
def test_independent_statements_become_separate_claims(answer: str, expected: list[str]) -> None:
    assert claims(answer) == expected


@pytest.mark.parametrize(
    "answer",
    [
        "Paris is the capital of France, and it has two million residents.",
        "Paris is the capital and largest city of France.",
        "She bought apples, pears, and plums.",
        "If Rome is closed, and Milan is open, the train is late.",
        'He said "Rome is old, and Milan is new" yesterday.',
        "The bridge (which is old, and Rome is proud of it) was closed.",
    ],
)
def test_sentences_stay_whole_when_a_split_would_lose_meaning(answer: str) -> None:
    assert claims(answer) == [answer]


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "What is the capital of France?",
        "I'm sorry, but I can't answer that.",
        "I do not know.",
        "The answer is not found in the provided context.",
        "Not found in provided context.",
        "Here are the capitals:",
        "Yes.",
        "I hope this helps!",
    ],
)
def test_text_without_factual_claims_is_skipped(answer: str) -> None:
    assert claims(answer) == []


@pytest.mark.parametrize(
    "answer",
    [
        "I'm sorry, but Paris is not in Italy.",
        "I don't know the year, but the king was Louis XIV.",
        "No bridge was built in 1900.",
        "The information is not available to patients before surgery.",
    ],
)
def test_facts_next_to_refusal_wording_are_kept(answer: str) -> None:
    assert claims(answer) == [answer]


def test_claims_refer_to_their_sentence() -> None:
    sentences = split_sentences("Really? Paris is big, and Rome is old. Oslo is cold.")
    indices = [claim.sentence_index for claim in RuleBasedClaimExtractor().extract(sentences)]
    assert indices == [1, 1, 2]
