"""Rule-based claim extraction."""

import re
from collections.abc import Iterator, Sequence

from groundgauge.schemas import Claim, Sentence, Span

_NON_CLAIM = re.compile(
    r"""^(?:
        (?:i['\u2019]?m|i\ am|we['\u2019]?re)\ (?:sorry|unable|not\ (?:sure|able))\b
          (?!.*\b(?:but|however)\b(?!\ (?:i|we)\b)).*
      | (?:unfortunately,?\ |sorry,?\ (?:but\ )?)?(?:i|we)\ (?:do\ not|don['\u2019]t|cannot|
          can['\u2019]t|can\ not|could\ not|couldn['\u2019]t)\ (?:know|find|answer|determine|say|
          tell|provide|help)\b(?!.*\b(?:but|however)\b).*
      | (?:the\ )?(?:answer|information)\ (?:is|was)\ not\ (?:found|provided|available|given)
          (?:\ in\ the\ (?:provided\ |given\ )?(?:context|documents?|text))?
      | not\ found(?:\ in\ (?:the\ )?(?:provided\ |given\ )?(?:context|documents?|text))?
      | (?:yes|no|sure|certainly|of\ course|hello|hi|thanks|thank\ you)
      | (?:i\ hope\ (?:this|that)\ helps|let\ me\ know\ if\b.*|feel\ free\ to\b.*)
    )[.!]*$""",
    re.IGNORECASE | re.VERBOSE,
)

_FINITE_VERB = re.compile(
    r"\b(?:am|is|are|was|were|has|have|had|does|do|did|will|would|can|could|may|might|must|"
    r"shall|should|became|began|won|made|took|held|led|ran|wrote|built|gave|went|\w{2,}ed)\b",
    re.IGNORECASE,
)
_JOINT = re.compile(r"\s*;\s*(?:(?:and|but|however,?)\s+)?|,\s+(?:and|but|whereas)\s+", re.I)
_SUBORDINATE = re.compile(
    r"^(?:although|as|because|before|after|even|if|once|since|though|unless|until|when|whether|"
    r"while)\b",
    re.IGNORECASE,
)
_PRONOUN = re.compile(
    r"^(?:he|her|his|i|it|its|one|she|that|their|there|these|they|this|those|we|which|who|you)\b",
    re.IGNORECASE,
)
_SUBJECT = re.compile(
    r"^(?:(?:the|a|an|each|every|most|some|many|all|both|no|another|its?)\s+\w+|[A-Z0-9])"
)


class RuleBasedClaimExtractor:
    """Treats each sentence as a claim, and splits clauses that clearly stand alone.

    Questions, refusals and pleasantries are skipped. The extractor is free and repeatable, but
    simple: it does not resolve pronouns, and it leaves a sentence whole when unsure. "Paris is the
    capital and largest city of France" therefore stays one claim. It is designed for English.
    """

    def extract(self, sentences: Sequence[Sentence], question: str | None = None) -> list[Claim]:
        """Return the claims in the sentences. The question is not used."""
        return [
            Claim(
                text=sentence.text[start:end],
                span=Span(start=sentence.span.start + start, end=sentence.span.start + end),
                sentence_index=index,
            )
            for index, sentence in enumerate(sentences)
            if _is_statement(sentence.text)
            for start, end in _split_clauses(sentence.text)
        ]


def _is_statement(text: str) -> bool:
    stripped = text.rstrip("\"'\u201d\u2019)] ")
    return not stripped.endswith(("?", "\uff1f", ":")) and not _NON_CLAIM.match(text)


def _split_clauses(text: str) -> Iterator[tuple[int, int]]:
    start = 0
    if not _SUBORDINATE.match(text):
        for joint in _JOINT.finditer(text):
            left, right = text[start : joint.start()], text[joint.end() :]
            if _stands_alone(left) and _stands_alone(right) and _balanced(text[: joint.start()]):
                yield start, joint.start()
                start = joint.end()
    yield start, len(text)


def _stands_alone(clause: str) -> bool:
    return bool(
        _SUBJECT.match(clause) and not _PRONOUN.match(clause) and _FINITE_VERB.search(clause)
    )


def _balanced(text: str) -> bool:
    if text.count('"') % 2:
        return False
    return all(
        text.count(opening) == text.count(closing)
        for opening, closing in (("(", ")"), ("[", "]"), ("\u201c", "\u201d"))
    )
