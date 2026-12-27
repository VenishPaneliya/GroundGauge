"""A word-overlap baseline."""

from collections.abc import Sequence

from groundgauge.evidence.retrieval import words
from groundgauge.schemas import Claim, Passage, VerificationScores


class WordOverlapVerifier:
    """Scores support as the share of the claim's words that appear in the passage.

    **This is a baseline for tests and benchmarks, not a usable checker.** It cannot detect
    contradictions, and "Paris is not in France" fully overlaps with "Paris is in France, not
    Spain".
    """

    def verify(self, claim: Claim, passages: Sequence[Passage]) -> list[VerificationScores]:
        """Return overlap scores. The contradiction score is always zero."""
        claim_words = set(words(claim.text))
        scores = []
        for passage in passages:
            shared = len(claim_words & set(words(passage.text)))
            support = shared / len(claim_words) if claim_words else 0.0
            scores.append(
                VerificationScores(support=support, contradiction=0.0, neutral=1 - support)
            )
        return scores
