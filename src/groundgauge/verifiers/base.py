"""The verifier interface."""

from collections.abc import Sequence
from typing import Protocol

from groundgauge.schemas import Claim, Passage, VerificationScores


class Verifier(Protocol):
    """Scores how passages relate to a claim.

    Implementations raise ``VerificationError`` when a check fails, for example because a service is
    unreachable. The evaluator records this as a failed check. Other exceptions are treated as bugs
    and are not caught.
    """

    def verify(self, claim: Claim, passages: Sequence[Passage]) -> Sequence[VerificationScores]:
        """Return one set of scores per passage, in the same order."""
        ...
