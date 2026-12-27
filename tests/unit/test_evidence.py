from itertools import pairwise

import pytest

from groundgauge import Claim, Span
from groundgauge.evidence import LexicalRetriever, SentenceWindowSplitter


def claim(text: str) -> Claim:
    return Claim(text=text, span=Span(start=0, end=len(text)), sentence_index=0)


def test_neighbouring_sentences_always_share_a_passage() -> None:
    sentences = [f"Fact number {n} is here." for n in range(8)]
    passages = [p.text for p in SentenceWindowSplitter().split([" ".join(sentences)])]

    for first, second in pairwise(sentences):
        assert any(first in text and second in text for text in passages)


def test_passages_keep_documents_and_positions() -> None:
    documents = ["One is. Two is. Three is. Four is.", "", "  Another   document.  "]
    passages = SentenceWindowSplitter().split(documents)

    assert {p.document_index for p in passages} == {0, 2}
    for passage in passages:
        source = documents[passage.document_index]
        assert source[passage.span.start : passage.span.end] == passage.text


@pytest.mark.parametrize("text", ["word " * 100, "x" * 500, "Short one. " + "word " * 60])
def test_long_text_is_cut_without_losing_words(text: str) -> None:
    passages = SentenceWindowSplitter(max_characters=50).split([text])

    assert all(len(p.text) <= 50 for p in passages)
    covered = {i for p in passages for i in range(p.span.start, p.span.end)}
    assert all(i in covered for i, character in enumerate(text) if not character.isspace())


@pytest.mark.parametrize("settings", [{"overlap": 3}, {"overlap": -1}, {"max_characters": 0}])
def test_invalid_splitter_settings_are_rejected(settings: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="must be"):
        SentenceWindowSplitter(**settings)


def test_most_relevant_passage_comes_first() -> None:
    passages = SentenceWindowSplitter(1, 0).split(
        ["Oslo is cold.", "Rome is old.", "Paris is the capital of France."]
    )
    ranked = LexicalRetriever().retrieve(claim("The capital of France is Paris."), passages)

    assert ranked[0].document_index == 2
    assert len(ranked) == 3


def test_retriever_respects_its_limit() -> None:
    passages = SentenceWindowSplitter(1, 0).split(["Oslo is cold.", "Rome is old."])
    ranked = LexicalRetriever(max_passages=1).retrieve(claim("Rome is old."), passages)
    assert [p.document_index for p in ranked] == [1]


def test_retriever_handles_no_passages_and_no_shared_words() -> None:
    passages = SentenceWindowSplitter().split(["Oslo is cold."])
    assert LexicalRetriever().retrieve(claim("x"), []) == []
    assert LexicalRetriever().retrieve(claim("Zebra!"), passages) == passages


def test_invalid_retriever_limit_is_rejected() -> None:
    with pytest.raises(ValueError, match="max_passages"):
        LexicalRetriever(max_passages=0)
