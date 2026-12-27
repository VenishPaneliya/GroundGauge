"""The claim extractor interface."""

from collections.abc import Sequence
from typing import Protocol

from groundgauge.schemas import Claim, Sentence


class ClaimExtractor(Protocol):
    """Extracts the factual claims an answer makes.

    Implementations raise ``ExtractionError`` when they cannot process an answer. Returning no
    claims means that the answer makes none.
    """

    def extract(self, sentences: Sequence[Sentence], question: str | None = None) -> list[Claim]:
        """Return the claims in the sentences of one answer.

        Each claim's ``span`` refers to positions in the answer, and ``sentence_index`` to an item
        of ``sentences``.
        """
        ...
