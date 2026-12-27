"""Rule-based sentence splitting that keeps exact character positions."""

import re
from collections.abc import Iterator

from groundgauge.schemas import Sentence, Span

# Abbreviations that are normally followed by more of the same sentence.
_ABBREVIATIONS = frozenset(
    [
        "adm",
        "approx",
        "capt",
        "cf",
        "col",
        "dept",
        "dr",
        "e.g",
        "eq",
        "etc",
        "fig",
        "figs",
        "gen",
        "gov",
        "hon",
        "i.e",
        "lt",
        "maj",
        "messrs",
        "mr",
        "mrs",
        "ms",
        "mt",
        "no",
        "nos",
        "op",
        "p",
        "pp",
        "prof",
        "rep",
        "rev",
        "sen",
        "sgt",
        "sr",
        "st",
        "v",
        "vol",
        "vs",
    ]
)
# Abbreviations that can also end a sentence: split only if a common sentence opener follows.
_AMBIGUOUS = frozenset(
    ["a.m", "co", "corp", "inc", "jr", "ltd", "p.m", "ph.d", "u.k", "u.n", "u.s", "u.s.a"]
)
_OPENERS = frozenset(
    [
        "a",
        "an",
        "although",
        "as",
        "at",
        "but",
        "by",
        "for",
        "he",
        "her",
        "his",
        "however",
        "i",
        "if",
        "in",
        "it",
        "its",
        "my",
        "on",
        "our",
        "she",
        "since",
        "some",
        "that",
        "the",
        "their",
        "there",
        "these",
        "they",
        "this",
        "those",
        "we",
        "when",
        "while",
        "you",
    ]
)

_TERMINATOR = re.compile(r"[.!?]+[\"'\u201d\u2019)\]]*(?=\s)|[\u3002\uff01\uff1f]+")
_LAST_WORD = re.compile(r"[^\s(\[\"\u201c]+$")
_NEXT_WORD = re.compile(r"[\s\"'\u201c\u2018(\[]*([^\s,;:.!?]*)")
_LIST_MARKER = re.compile(r"(?:[-*+\u2022]|\d{1,3}[.)]|#{1,6})\s+")
_BLOCK = re.compile(r"[^\n]*\S[^\n]*")
_WRAPPED_LINE = re.compile(r"\n(?=[^\S\n]*[a-z])")


def split_sentences(text: str) -> tuple[Sentence, ...]:
    """Split text into sentences.

    Line breaks end a sentence, except where the next line starts with a lower-case letter, which
    suggests wrapped text. List markers and heading marks are left out. Each sentence's ``text``
    is exactly ``text[span.start:span.end]``.
    """
    sentences = []
    joined = _WRAPPED_LINE.sub(" ", text)  # Same length, so positions still match.
    for block in _BLOCK.finditer(joined):
        for start, end in _split_block(joined, block.start(), block.end()):
            sentences.append(Sentence(text=text[start:end], span=Span(start=start, end=end)))
    return tuple(sentences)


def _split_block(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    while start < end and text[start].isspace():
        start += 1
    if marker := _LIST_MARKER.match(text, start, end):
        start = marker.end()
    for match in _TERMINATOR.finditer(text, start, end):
        if _ends_sentence(text, start, match, end):
            yield from _trimmed(text, start, match.end())
            start = match.end()
    yield from _trimmed(text, start, end)


def _trimmed(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if any(character.isalnum() for character in text[start:end]):
        yield start, end


def _ends_sentence(text: str, start: int, match: re.Match[str], end: int) -> bool:
    following = _NEXT_WORD.match(text, match.end(), end)
    next_word = following.group(1) if following else ""
    if not match.group().startswith("."):
        return not next_word[:1].islower()
    if next_word[:1].islower():
        return False
    before = _LAST_WORD.search(text[start : match.start()])
    word = before.group().lower() if before else ""
    if word in _ABBREVIATIONS:
        return False
    if word in _AMBIGUOUS:
        return next_word.lower() in _OPENERS
    # A single letter is usually an initial, as in "J. Smith".
    return not (len(word) == 1 and word.isalpha() and word != "i")
