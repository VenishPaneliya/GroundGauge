"""Choosing which passages to check a claim against."""

import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

from groundgauge.schemas import Claim, Passage

_WORD = re.compile(r"\w+")
_K1 = 1.5
_B = 0.75


def words(text: str) -> list[str]:
    """Return the lower-case words of a text."""
    return _WORD.findall(text.lower())


class EvidenceRetriever(Protocol):
    """Selects the passages a claim is checked against. It does not judge them."""

    def retrieve(self, claim: Claim, passages: Sequence[Passage]) -> Sequence[Passage]:
        """Return the passages to check, most relevant first."""
        ...


class LexicalRetriever:
    """Ranks passages by the words they share with the claim, using BM25.

    Every passage is returned while there are at most ``max_passages``, even if it shares no words
    with the claim, because a paraphrase may not. Beyond that, the lowest-ranked are left out and
    the evaluator warns about it.
    """

    def __init__(self, max_passages: int = 32) -> None:
        """Create a retriever."""
        if max_passages < 1:
            raise ValueError("max_passages must be at least 1")
        self.max_passages = max_passages

    def describe(self) -> dict[str, int]:
        """Return the settings to record with each result."""
        return {"max_passages": self.max_passages}

    def retrieve(self, claim: Claim, passages: Sequence[Passage]) -> list[Passage]:
        """Return up to ``max_passages`` passages, most relevant first."""
        if not passages:
            return []
        counts = [Counter(words(passage.text)) for passage in passages]
        lengths = [count.total() for count in counts]
        mean_length = sum(lengths) / len(lengths) or 1.0
        scores = [0.0] * len(passages)
        for term in sorted(set(words(claim.text))):
            containing = sum(term in count for count in counts)
            weight = math.log(1 + (len(counts) - containing + 0.5) / (containing + 0.5))
            for index, count in enumerate(counts):
                damping = _K1 * (1 - _B + _B * lengths[index] / mean_length)
                scores[index] += weight * count[term] * (_K1 + 1) / (count[term] + damping)
        ranking = sorted(range(len(passages)), key=lambda index: (-scores[index], index))
        return [passages[index] for index in ranking[: self.max_passages]]
