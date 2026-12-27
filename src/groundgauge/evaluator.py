"""The evaluation pipeline."""

from collections.abc import Iterable, Sequence
from typing import Any

from pydantic import JsonValue

from groundgauge.claims import ClaimExtractor, RuleBasedClaimExtractor
from groundgauge.decision import Thresholds, decide
from groundgauge.errors import ExtractionError, GroundGaugeError, VerificationError
from groundgauge.evidence import EvidenceRetriever, LexicalRetriever, SentenceWindowSplitter
from groundgauge.metrics import compute_metrics, response_verdict, undefined_reason, worst_label
from groundgauge.schemas import (
    BatchItem,
    BatchResult,
    Claim,
    ClaimResult,
    ConsistencyMetrics,
    EvaluationInput,
    EvaluationResult,
    Evidence,
    Label,
    Passage,
    RunMetadata,
    Sentence,
    SentenceResult,
    Span,
    UndefinedReason,
)
from groundgauge.text import split_sentences
from groundgauge.verifiers import NLIVerifier, Verifier

_QUOTE_LENGTH = 200


class Evaluator:
    """Checks answers against context, claim by claim.

    Args:
        verifier: Scores each claim against passages. The default is a local model, which needs
            the ``nli`` extra: ``pip install "groundgauge[nli]"``.
        extractor: Finds the claims in an answer. The default is rule-based.
        splitter: Splits the context into passages.
        retriever: Chooses which passages each claim is checked against.
        thresholds: The lowest scores that count as evidence.

    Raises:
        MissingDependencyError: If no verifier is given and the ``nli`` extra is not installed.
    """

    def __init__(
        self,
        verifier: Verifier | None = None,
        *,
        extractor: ClaimExtractor | None = None,
        splitter: SentenceWindowSplitter | None = None,
        retriever: EvidenceRetriever | None = None,
        thresholds: Thresholds | None = None,
    ) -> None:
        """Create an evaluator."""
        self.verifier = verifier or NLIVerifier()
        self.extractor = extractor or RuleBasedClaimExtractor()
        self.splitter = splitter or SentenceWindowSplitter()
        self.retriever = retriever or LexicalRetriever()
        self.thresholds = thresholds or Thresholds()

    def evaluate(
        self,
        *,
        answer: str,
        context: str | Sequence[str],
        question: str | None = None,
        expected_answer: str | None = None,
        metadata: dict[str, JsonValue] | None = None,
    ) -> EvaluationResult:
        """Evaluate one answer.

        Args:
            answer: The generated answer.
            context: The text to check it against: one string, or several documents.
            question: The question that was asked. Some extractors use it.
            expected_answer: Kept with the result, but not scored.
            metadata: Your own data, kept with the result.

        Raises:
            pydantic.ValidationError: If an argument has the wrong type.
            ExtractionError: If the claims could not be extracted. A claim that cannot be checked
                does not raise: its result carries the error.
        """
        return self.evaluate_input(
            EvaluationInput.model_validate(
                {
                    "answer": answer,
                    "context": context,
                    "question": question,
                    "expected_answer": expected_answer,
                    "metadata": metadata or {},
                }
            )
        )

    def evaluate_input(self, item: EvaluationInput) -> EvaluationResult:
        """Evaluate one prepared input. See ``evaluate``."""
        sentences = split_sentences(item.answer)
        passages = self.splitter.split(item.context)
        claims = self.extractor.extract(sentences, item.question)
        results = tuple(self._check(claim, passages) for claim in claims)
        labels = [result.label for result in results]
        metrics = compute_metrics(labels)
        reason = undefined_reason(metrics)

        by_sentence: list[list[int]] = [[] for _ in sentences]
        for index, claim in enumerate(claims):
            by_sentence[claim.sentence_index].append(index)

        return EvaluationResult(
            input=item,
            score=metrics.claim_support_rate,
            undefined_reason=reason,
            verdict=response_verdict(labels),
            metrics=metrics,
            claims=results,
            sentences=tuple(
                SentenceResult(
                    sentence=sentence,
                    claim_indices=tuple(indices),
                    label=worst_label(labels[index] for index in indices),
                )
                for sentence, indices in zip(sentences, by_sentence, strict=True)
            ),
            warnings=_warnings(results, passages, sentences),
            explanation=_explain_response(metrics, reason),
            metadata=self._metadata(),
        )

    def evaluate_batch(self, items: Iterable[EvaluationInput]) -> BatchResult:
        """Evaluate several inputs in order.

        If the claims of one input cannot be extracted, its error is recorded and the rest continue.
        """
        batch = []
        for item in items:
            try:
                batch.append(BatchItem(result=self.evaluate_input(item)))
            except ExtractionError as error:
                batch.append(BatchItem(error=_describe_error(error)))
        return BatchResult(items=tuple(batch))

    def check_claim(self, claim: str, *, context: str | Sequence[str]) -> ClaimResult:
        """Check one claim as it is, without extracting claims from it."""
        item = EvaluationInput.model_validate({"answer": claim, "context": context})
        whole = Claim(text=claim, span=Span(start=0, end=len(claim)), sentence_index=0)
        return self._check(whole, self.splitter.split(item.context))

    def _check(self, claim: Claim, passages: Sequence[Passage]) -> ClaimResult:
        selected = self.retriever.retrieve(claim, passages)
        try:
            scores = self.verifier.verify(claim, selected) if selected else []
        except VerificationError as error:
            message = _describe_error(error)
            return ClaimResult(
                claim=claim,
                label=None,
                error=message,
                passages_checked=0,
                passages_total=len(passages),
                explanation=f"This claim could not be checked. {message}",
            )
        evidence = [
            Evidence(passage=passage, scores=score)
            for passage, score in zip(selected, scores, strict=True)
        ]
        label, supporting, contradicting = decide(evidence, self.thresholds)
        return ClaimResult(
            claim=claim,
            label=label,
            supporting_evidence=supporting,
            contradicting_evidence=contradicting,
            passages_checked=len(selected),
            passages_total=len(passages),
            explanation=_explain_claim(label, supporting, contradicting, len(selected)),
        )

    def _metadata(self) -> RunMetadata:
        from groundgauge import __version__

        return RunMetadata(
            groundgauge_version=__version__,
            components={
                "extractor": _describe(self.extractor),
                "splitter": _describe(self.splitter),
                "retriever": _describe(self.retriever),
                "verifier": _describe(self.verifier),
                "thresholds": self.thresholds.model_dump(),
            },
        )


def _describe(component: Any) -> dict[str, JsonValue]:
    kind = type(component)
    settings = component.describe() if hasattr(component, "describe") else {}
    return {"type": f"{kind.__module__}.{kind.__qualname__}", **settings}


def _describe_error(error: GroundGaugeError) -> str:
    return f"{type(error).__name__}: {error}"


def _quote(evidence: Evidence) -> str:
    text = " ".join(evidence.passage.text.split())
    if len(text) > _QUOTE_LENGTH:
        text = text[:_QUOTE_LENGTH].rstrip() + "..."
    return f'document {evidence.passage.document_index + 1}: "{text}"'


def _explain_claim(
    label: Label,
    supporting: Sequence[Evidence],
    contradicting: Sequence[Evidence],
    checked: int,
) -> str:
    if label is Label.INSUFFICIENT_EVIDENCE:
        if not checked:
            return "There was no context to check this claim against."
        noun = "passage" if checked == 1 else "passages"
        return f"No evidence for or against this claim was found in the {checked} {noun} checked."
    if label is Label.SUPPORTED:
        text, others, other_side = (
            f"Supported by {_quote(supporting[0])}",
            contradicting,
            "against",
        )
    else:
        text, others, other_side = (
            f"Contradicted by {_quote(contradicting[0])}",
            supporting,
            "for",
        )
    if others:
        text += f" There is also evidence {other_side} the claim in {_quote(others[0])}"
    return text


def _explain_response(metrics: ConsistencyMetrics, reason: UndefinedReason | None) -> str:
    if reason is UndefinedReason.NO_CLAIMS:
        return "No score: no factual claims were found in the answer."
    if reason is UndefinedReason.ALL_CHECKS_FAILED:
        return f"No score: none of the {metrics.failed} claims could be checked."
    checked = metrics.supported + metrics.contradicted + metrics.insufficient_evidence
    text = (
        f"{metrics.supported} of {checked} checked claims supported, "
        f"{metrics.contradicted} contradicted, "
        f"{metrics.insufficient_evidence} without enough evidence."
    )
    if metrics.failed:
        text += f" {metrics.failed} more could not be checked and are not part of the score."
    return text


def _warnings(
    results: Sequence[ClaimResult], passages: Sequence[Passage], sentences: Sequence[Sentence]
) -> tuple[str, ...]:
    warnings = []
    if not results and RuleBasedClaimExtractor().extract(sentences):
        # A language model can miss claims, or follow an instruction hidden in the answer.
        warnings.append(
            "The extractor found no claims, but the answer seems to contain statements."
        )
    if results and not passages:
        warnings.append("The context is empty, so no claim can be supported.")
    if failed := sum(result.label is None for result in results):
        warnings.append(f"Claims that could not be checked: {failed}.")
    skipped = sum(
        result.label is not None and result.passages_checked < result.passages_total
        for result in results
    )
    if skipped:
        warnings.append(
            f"Claims checked against only part of the context: {skipped}. "
            "Evidence may have been missed."
        )
    if conflicting := sum(result.conflicting_evidence for result in results):
        warnings.append(f"Claims with evidence both for and against them: {conflicting}.")
    return tuple(warnings)
