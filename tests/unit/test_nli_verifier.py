import pytest

from groundgauge import Evaluator, MissingDependencyError
from groundgauge.verifiers import nli
from groundgauge.verifiers.nli import label_columns


def test_label_order_is_read_from_the_model() -> None:
    columns = label_columns({0: "entailment", 1: "neutral", 2: "contradiction"})
    assert columns == {"support": 0, "neutral": 1, "contradiction": 2}
    columns = label_columns({0: "CONTRADICTION", 1: "ENTAILMENT", 2: "NEUTRAL"})
    assert columns == {"contradiction": 0, "support": 1, "neutral": 2}


@pytest.mark.parametrize(
    "labels",
    [
        {0: "entailment", 1: "not_entailment"},
        {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"},
        {0: "entailment", 1: "neutral", 2: "contradiction", 3: "other"},
    ],
)
def test_models_without_the_three_labels_are_rejected(labels: dict[int, str]) -> None:
    with pytest.raises(ValueError, match="exactly the labels"):
        label_columns(labels)


def test_missing_packages_give_the_install_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nli, "find_spec", lambda name: None)
    with pytest.raises(MissingDependencyError, match=r"pip install \"groundgauge\[nli\]\""):
        Evaluator()
