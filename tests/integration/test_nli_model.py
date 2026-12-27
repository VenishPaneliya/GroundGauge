"""Runs the verifier with a tiny, randomly initialised model, so nothing is downloaded."""

from pathlib import Path

import pytest

from groundgauge import Claim, Evaluator, Passage, Span, VerificationError
from groundgauge.verifiers import NLIVerifier

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

WORDS = ["paris", "is", "big", "rome", "old", ".", "the", "city"]


@pytest.fixture(scope="module")
def model_folder(tmp_path_factory: pytest.TempPathFactory) -> str:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.normalizers import Lowercase
    from tokenizers.pre_tokenizers import Whitespace

    folder: Path = tmp_path_factory.mktemp("model")
    vocabulary = {word: index for index, word in enumerate(["[PAD]", "[UNK]", *WORDS])}
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.normalizer = Lowercase()
    tokenizer.pre_tokenizer = Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]", model_max_length=32
    ).save_pretrained(folder)
    torch.manual_seed(0)
    config = transformers.BertConfig(
        vocab_size=len(vocabulary),
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=8,
        max_position_embeddings=32,
        id2label={0: "contradiction", 1: "entailment", 2: "neutral"},
        label2id={"contradiction": 0, "entailment": 1, "neutral": 2},
    )
    transformers.BertForSequenceClassification(config).save_pretrained(folder)
    return str(folder)


def passage(text: str) -> Passage:
    return Passage(text=text, document_index=0, span=Span(start=0, end=len(text)))


CLAIM = Claim(text="Paris is big.", span=Span(start=0, end=13), sentence_index=0)


def test_scores_are_probabilities_and_do_not_depend_on_batching(model_folder: str) -> None:
    passages = [passage("Rome is old."), passage("Paris."), passage("The city is big. " * 3)]
    together = NLIVerifier(model_folder, device="cpu", batch_size=3).verify(CLAIM, passages)
    alone = NLIVerifier(model_folder, device="cpu", batch_size=1).verify(CLAIM, passages)

    assert len(together) == 3
    for one, other in zip(together, alone, strict=True):
        assert one.support + one.contradiction + one.neutral == pytest.approx(1)
        assert one.support == pytest.approx(other.support, abs=1e-5)


def test_text_too_long_for_the_model_is_an_error_not_a_cut(model_folder: str) -> None:
    verifier = NLIVerifier(model_folder, device="cpu")
    with pytest.raises(VerificationError, match="max_characters"):
        verifier.verify(CLAIM, [passage("Paris is big. " * 20)])


def test_evaluator_records_the_model(model_folder: str) -> None:
    result = Evaluator(NLIVerifier(model_folder, device="cpu")).evaluate(
        answer="Paris is big.", context="Rome is old."
    )
    assert result.metadata.components["verifier"]["model"] == model_folder
    assert result.score is not None
