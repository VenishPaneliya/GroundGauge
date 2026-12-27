"""Turning passage scores into one label per claim."""

from collections.abc import Sequence
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from groundgauge.schemas import Evidence, Label


class Thresholds(BaseModel):
    """The lowest score at which a passage counts as evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    support: float = Field(default=0.5, gt=0, le=1)
    contradiction: float = Field(default=0.5, gt=0, le=1)


class Decision(NamedTuple):
    """A claim's label and the passages behind it, strongest first."""

    label: Label
    supporting: tuple[Evidence, ...]
    contradicting: tuple[Evidence, ...]


def decide(evidence: Sequence[Evidence], thresholds: Thresholds) -> Decision:
    """Label a claim from its scored passages.

    If passages disagree, the side with the higher top score decides, and a tie counts as a
    contradiction. Both sides are returned so that the conflict stays visible.
    """
    supporting = tuple(
        sorted(
            (item for item in evidence if item.scores.support >= thresholds.support),
            key=lambda item: -item.scores.support,
        )
    )
    contradicting = tuple(
        sorted(
            (item for item in evidence if item.scores.contradiction >= thresholds.contradiction),
            key=lambda item: -item.scores.contradiction,
        )
    )
    best_support = supporting[0].scores.support if supporting else 0.0
    best_contradiction = contradicting[0].scores.contradiction if contradicting else 0.0
    if not supporting and not contradicting:
        label = Label.INSUFFICIENT_EVIDENCE
    elif best_support > best_contradiction:
        label = Label.SUPPORTED
    else:
        label = Label.CONTRADICTED
    return Decision(label, supporting, contradicting)
