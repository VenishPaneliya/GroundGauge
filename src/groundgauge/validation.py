"""Measuring how well an evaluator's labels agree with human labels.

These figures describe the evaluator, not the answers it evaluates.
"""

import math
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Sequence

from pydantic import BaseModel, ConfigDict, Field

from groundgauge.evaluator import Evaluator
from groundgauge.schemas import Label

_Z95 = 1.959963984540054
_Pair = tuple[Label, Label]


class LabelledClaim(BaseModel):
    """A claim, its context and the label a person gave it.

    Give claims that are related, such as those from one answer, the same ``group``. They tend to
    be right or wrong together, and the intervals allow for that.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    claim: str = Field(min_length=1)
    context: str | tuple[str, ...]
    label: Label
    group: str | None = None


class Proportion(BaseModel):
    """A share of cases, with an approximate 95% confidence interval.

    All values are ``None`` if there were no cases to measure.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float | None
    low: float | None
    high: float | None
    total: int = Field(ge=0)

    def __str__(self) -> str:
        """Show the value with its interval and number of cases."""
        if self.value is None or self.low is None or self.high is None:
            return "undefined (no cases)"
        return f"{self.value:.3f} [{self.low:.3f}, {self.high:.3f}] (n={self.total})"


class LabelAgreement(BaseModel):
    """Agreement for one label."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    precision: Proportion
    """Of the claims given this label, the share where the person agreed."""
    recall: Proportion
    """Of the claims to which the person gave this label, the share that also received it."""
    f1: float | None


class ProblemDetection(BaseModel):
    """How well unsupported claims are found.

    Contradicted claims and claims with insufficient evidence both count as problems, so confusing
    the two is not an error here.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    precision: Proportion
    recall: Proportion
    f1: float | None
    false_positive_rate: Proportion
    """Of the supported claims, the share wrongly reported as problems."""
    false_negative_rate: Proportion
    """Of the problems, the share wrongly reported as supported."""


class AgreementReport(BaseModel):
    """How an evaluator's labels compare with human labels.

    Failed checks have no label. They are counted in ``failed`` and left out of everything else.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    compared: int
    failed: int
    confusion: dict[Label, dict[Label, int]]
    """Counts by human label, then by the evaluator's label."""
    accuracy: Proportion
    majority_baseline: float | None
    """The accuracy of always giving the most common human label. Compare ``accuracy`` with it."""
    macro_f1: float | None
    """The mean F1 over the labels that people used."""
    labels: dict[Label, LabelAgreement]
    problems: ProblemDetection

    def __str__(self) -> str:
        """Show the main figures as text."""
        lines = [
            f"Compared {self.compared} claims with human labels ({self.failed} checks failed)",
            f"accuracy: {self.accuracy}",
            f"majority baseline: {_number(self.majority_baseline)}",
            f"macro F1: {_number(self.macro_f1)}",
        ]
        for label, agreement in self.labels.items():
            lines += [
                f"{label}",
                f"  precision: {agreement.precision}",
                f"  recall:    {agreement.recall}",
                f"  F1:        {_number(agreement.f1)}",
            ]
        lines += [
            "Problem detection (contradicted or insufficient evidence)",
            f"  precision: {self.problems.precision}",
            f"  recall:    {self.problems.recall}",
            f"  F1:        {_number(self.problems.f1)}",
            f"  false positive rate: {self.problems.false_positive_rate}",
            f"  false negative rate: {self.problems.false_negative_rate}",
        ]
        return "\n".join(lines)


def validate(evaluator: Evaluator, examples: Iterable[LabelledClaim]) -> AgreementReport:
    """Check labelled claims with an evaluator, and compare the labels.

    Claim extraction is skipped, so this measures the other stages only. Do not use the same
    examples to choose settings and to report results.
    """
    examples = list(examples)
    predicted = [
        evaluator.check_claim(example.claim, context=example.context).label for example in examples
    ]
    groups = [
        ("single", index) if example.group is None else ("group", example.group)
        for index, example in enumerate(examples)
    ]
    return compare_labels(predicted, [example.label for example in examples], groups=groups)


def compare_labels(
    predicted: Sequence[Label | None],
    human: Sequence[Label],
    *,
    groups: Sequence[Hashable] | None = None,
) -> AgreementReport:
    """Compare two sequences of labels for the same claims.

    Args:
        predicted: The evaluator's labels, with ``None`` for failed checks.
        human: The human labels.
        groups: Marks related claims with equal values. By default, all claims are independent.
    """
    if groups is None:
        groups = range(len(human))
    if not len(predicted) == len(human) == len(groups):
        raise ValueError("predicted, human and groups must have the same length")

    clusters: dict[Hashable, list[_Pair]] = defaultdict(list)
    for prediction, truth, group in zip(predicted, human, groups, strict=True):
        if prediction is not None:
            clusters[group].append((Label(truth), Label(prediction)))
    grouped = list(clusters.values())
    pairs = [pair for cluster in grouped for pair in cluster]

    confusion = {truth: dict.fromkeys(Label, 0) for truth in Label}
    for truth, prediction in pairs:
        confusion[truth][prediction] += 1
    truth_counts = {truth: sum(row.values()) for truth, row in confusion.items()}

    labels = {label: _label_agreement(grouped, label) for label in Label}
    used = [agreement.f1 or 0.0 for label, agreement in labels.items() if truth_counts[label]]
    supported = Label.SUPPORTED
    return AgreementReport(
        compared=len(pairs),
        failed=len(predicted) - len(pairs),
        confusion=confusion,
        accuracy=_proportion(grouped, lambda pair: True, lambda pair: pair[0] is pair[1]),
        majority_baseline=max(truth_counts.values()) / len(pairs) if pairs else None,
        macro_f1=sum(used) / len(used) if used else None,
        labels=labels,
        problems=ProblemDetection(
            precision=_proportion(
                grouped,
                lambda pair: pair[1] is not supported,
                lambda pair: pair[0] is not supported,
            ),
            recall=_proportion(
                grouped,
                lambda pair: pair[0] is not supported,
                lambda pair: pair[1] is not supported,
            ),
            f1=_f1(
                sum(t is not supported and p is not supported for t, p in pairs),
                sum(p is not supported for _, p in pairs),
                sum(t is not supported for t, _ in pairs),
            ),
            false_positive_rate=_proportion(
                grouped,
                lambda pair: pair[0] is supported,
                lambda pair: pair[1] is not supported,
            ),
            false_negative_rate=_proportion(
                grouped,
                lambda pair: pair[0] is not supported,
                lambda pair: pair[1] is supported,
            ),
        ),
    )


def _label_agreement(clusters: Sequence[Sequence[_Pair]], label: Label) -> LabelAgreement:
    pairs = [pair for cluster in clusters for pair in cluster]
    return LabelAgreement(
        precision=_proportion(
            clusters, lambda pair: pair[1] is label, lambda pair: pair[0] is label
        ),
        recall=_proportion(clusters, lambda pair: pair[0] is label, lambda pair: pair[1] is label),
        f1=_f1(
            sum(truth is label and prediction is label for truth, prediction in pairs),
            sum(prediction is label for _, prediction in pairs),
            sum(truth is label for truth, _ in pairs),
        ),
    )


def _f1(correct: int, predicted: int, actual: int) -> float | None:
    return 2 * correct / (predicted + actual) if predicted + actual else None


def _proportion(
    clusters: Sequence[Sequence[_Pair]],
    included: Callable[[_Pair], bool],
    success: Callable[[_Pair], bool],
) -> Proportion:
    counts = []
    for cluster in clusters:
        cases = [success(pair) for pair in cluster if included(pair)]
        if cases:
            counts.append((sum(cases), len(cases)))
    return clustered_proportion(counts)


def clustered_proportion(counts: Sequence[tuple[int, int]]) -> Proportion:
    """Estimate a proportion from (successes, cases) per group.

    Uses the Wilson score interval. Related cases carry less information than independent ones, so
    the number of cases is first divided by the design effect: the variance between groups relative
    to that of independent cases. The design effect is never taken to be below 1, and is adjusted
    for the number of groups as proposed by Korn and Graubard (1998). If all cases have the same
    outcome it cannot be estimated, and the number of groups is used instead.

    The interval is approximate. With few groups, or shares near 0 or 1, it can be too narrow.
    """
    total = sum(cases for _, cases in counts)
    if not total:
        return Proportion(value=None, low=None, high=None, total=0)
    share = sum(successes for successes, _ in counts) / total
    groups = len(counts)
    independent = share * (1 - share) / total
    if groups == total:
        effective = float(total)
    elif groups == 1 or not independent:
        effective = float(groups)
    else:
        between = sum((successes - share * cases) ** 2 for successes, cases in counts)
        variance = between * groups / (groups - 1) / total**2
        effective = total / max(1.0, variance / independent)
        effective *= (_Z95 / _t95(groups - 1)) ** 2

    scale = 1 + _Z95**2 / effective
    centre = (share + _Z95**2 / (2 * effective)) / scale
    margin = (
        _Z95 / scale * math.sqrt(share * (1 - share) / effective + _Z95**2 / (4 * effective**2))
    )
    return Proportion(
        value=share,
        low=0.0 if share == 0 else max(0.0, centre - margin),
        high=1.0 if share == 1 else min(1.0, centre + margin),
        total=total,
    )


def _t95(degrees: int) -> float:
    """Approximate the two-sided 95% critical value of Student's t distribution."""
    if degrees <= 4:
        return (12.706, 4.303, 3.182, 2.776)[degrees - 1]
    z = _Z95
    return (
        z
        + (z**3 + z) / (4 * degrees)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * degrees**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * degrees**3)
    )


def _number(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.3f}"
