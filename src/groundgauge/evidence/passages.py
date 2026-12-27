"""Splitting documents into overlapping passages."""

from collections.abc import Iterator, Sequence

from groundgauge.schemas import Passage, Span
from groundgauge.text import split_sentences


class SentenceWindowSplitter:
    """Groups neighbouring sentences into overlapping passages.

    With the defaults, every pair of neighbouring sentences appears together in some passage, unless
    the pair is longer than ``max_characters``. This helps when one sentence refers to another, as
    in "France is in Europe. Its capital is Paris."

    Args:
        sentences_per_passage: The most sentences in one passage.
        overlap: How many sentences neighbouring passages share.
        max_characters: The longest passage. Longer sentences are cut between words.
    """

    def __init__(
        self, sentences_per_passage: int = 3, overlap: int = 1, max_characters: int = 1200
    ) -> None:
        """Create a splitter."""
        if not 0 <= overlap < sentences_per_passage:
            raise ValueError("overlap must be at least 0 and less than sentences_per_passage")
        if max_characters < 1:
            raise ValueError("max_characters must be at least 1")
        self.sentences_per_passage = sentences_per_passage
        self.overlap = overlap
        self.max_characters = max_characters

    def describe(self) -> dict[str, int]:
        """Return the settings to record with each result."""
        return {
            "sentences_per_passage": self.sentences_per_passage,
            "overlap": self.overlap,
            "max_characters": self.max_characters,
        }

    def split(self, documents: Sequence[str]) -> list[Passage]:
        """Split each document. Passages never cross documents."""
        return [
            Passage(text=document[start:end], document_index=index, span=Span(start=start, end=end))
            for index, document in enumerate(documents)
            for start, end in self._windows(document)
        ]

    def _windows(self, document: str) -> Iterator[tuple[int, int]]:
        units = [
            piece
            for sentence in split_sentences(document)
            for piece in self._pieces(document, sentence.span.start, sentence.span.end)
        ]
        first = 0
        while first < len(units):
            last = first
            while (
                last + 1 < len(units)
                and last + 1 - first < self.sentences_per_passage
                and units[last + 1][1] - units[first][0] <= self.max_characters
            ):
                last += 1
            yield units[first][0], units[last][1]
            if last + 1 == len(units):
                return
            first = max(first + 1, last + 1 - self.overlap)

    def _pieces(self, text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
        while end - start > self.max_characters:
            limit = start + self.max_characters
            cut = max(text.rfind(space, start + 1, limit + 1) for space in " \n\t")
            if cut == -1:
                cut = limit
            yield start, cut
            start = cut
            while start < end and text[start].isspace():
                start += 1
        if start < end:
            yield start, end
