"""Verification with a local natural language inference (NLI) model."""

from collections.abc import Sequence
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any

from groundgauge.errors import MissingDependencyError, VerificationError
from groundgauge.schemas import Claim, Passage, VerificationScores

if TYPE_CHECKING:
    from pydantic import JsonValue

DEFAULT_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
_PINNED_REVISIONS = {
    DEFAULT_MODEL: "b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7",
    "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli": "6f5cf0a2b59cabb106aca4c287eed12e357e90eb",
}


class NLIVerifier:
    """Checks claims with a model trained to detect entailment and contradiction.

    The model is downloaded from the Hugging Face Hub on first use, and then runs locally. Any
    sequence classification model with entailment, neutral and contradiction labels works.

    Text is never cut to fit the model. If a claim and passage are too long together, the check
    fails with an error instead.

    Args:
        model: A Hugging Face model name or a local folder.
        revision: The exact model version. The suggested models have a pinned default.
        device: For example ``"cpu"`` or ``"cuda"``. By default, a CUDA GPU is used if available.
        batch_size: How many passages to score at once.

    Raises:
        MissingDependencyError: If PyTorch or Transformers is not installed.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        revision: str | None = None,
        device: str | None = None,
        batch_size: int = 8,
    ) -> None:
        """Create a verifier. The model itself is loaded on first use."""
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        missing = [name for name in ("torch", "transformers") if find_spec(name) is None]
        if missing:
            raise MissingDependencyError(
                f"NLIVerifier needs {' and '.join(missing)}. "
                'Install the extra dependencies with: pip install "groundgauge[nli]"'
            )
        self.model = model
        self.revision = revision or _PINNED_REVISIONS.get(model)
        self.device = device
        self.batch_size = batch_size
        self._loaded: tuple[Any, Any, dict[str, int]] | None = None

    def describe(self) -> "dict[str, JsonValue]":
        """Return the settings to record with each result."""
        return {
            "model": self.model,
            "revision": self.revision,
            "device": self.device,
            "batch_size": self.batch_size,
        }

    def verify(self, claim: Claim, passages: Sequence[Passage]) -> list[VerificationScores]:
        """Return the model's label probabilities for each passage."""
        import torch

        tokenizer, model, columns = self._load()
        limit = min(tokenizer.model_max_length, model.config.max_position_embeddings)
        scores: list[VerificationScores] = []
        for start in range(0, len(passages), self.batch_size):
            batch = passages[start : start + self.batch_size]
            inputs = tokenizer(
                [passage.text for passage in batch],
                [claim.text] * len(batch),
                padding=True,
                truncation=False,
                return_tensors="pt",
            )
            length = inputs["input_ids"].shape[1]
            if length > limit:
                raise VerificationError(
                    f"a passage and claim together have {length} tokens, but the model accepts "
                    f"{limit}. Use a smaller max_characters in SentenceWindowSplitter."
                )
            with torch.inference_mode():
                logits = model(**inputs.to(model.device)).logits
            for row in torch.softmax(logits.double(), dim=-1).tolist():
                scores.append(
                    VerificationScores(
                        **{name: min(1.0, row[column]) for name, column in columns.items()}
                    )
                )
        return scores

    def _load(self) -> tuple[Any, Any, dict[str, int]]:
        if self._loaded is None:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            tokenizer = AutoTokenizer.from_pretrained(self.model, revision=self.revision)
            model = AutoModelForSequenceClassification.from_pretrained(
                self.model, revision=self.revision, dtype=torch.float32
            )
            columns = label_columns(model.config.id2label)
            self._loaded = tokenizer, model.to(device).eval(), columns
            self.device = device
        return self._loaded


def label_columns(id2label: dict[int, str]) -> dict[str, int]:
    """Find which model output belongs to which score, using the label names.

    The order differs between models, so it must not be assumed.
    """
    prefixes = {"entail": "support", "contradict": "contradiction", "neutral": "neutral"}
    columns = {
        name: index
        for index, label in id2label.items()
        for prefix, name in prefixes.items()
        if label.lower().startswith(prefix)
    }
    if len(columns) != len(prefixes) or len(id2label) != len(prefixes):
        raise ValueError(
            "the model must have exactly the labels entailment, neutral and contradiction, "
            f"but it has: {', '.join(id2label.values())}"
        )
    return columns
