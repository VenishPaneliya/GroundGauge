import pytest

from groundgauge.text import split_sentences


def texts(text: str) -> list[str]:
    return [sentence.text for sentence in split_sentences(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("One. Two! Three?", ["One.", "Two!", "Three?"]),
        ("Dr. Smith met Mrs. Jones. They spoke.", ["Dr. Smith met Mrs. Jones.", "They spoke."]),
        ("It costs 3.5 dollars. Cheap.", ["It costs 3.5 dollars.", "Cheap."]),
        ("J. R. R. Tolkien wrote it.", ["J. R. R. Tolkien wrote it."]),
        ("He lives in the U.S. The house is red.", ["He lives in the U.S.", "The house is red."]),
        ("The U.S. Senate voted.", ["The U.S. Senate voted."]),
        ('He said "Stop." Then he left.', ['He said "Stop."', "Then he left."]),
        ("Use fruit, e.g. apples. Eat it.", ["Use fruit, e.g. apples.", "Eat it."]),
        ("Wait... what happened?", ["Wait... what happened?"]),
        ("- First item\n- Second item", ["First item", "Second item"]),
        ("1. First.\n2. Second.", ["First.", "Second."]),
        ("## Title\n\nBody text.", ["Title", "Body text."]),
        ("A line that\nwraps here. Next.", ["A line that\nwraps here.", "Next."]),
        ("巴黎是首都。人口很多。", ["巴黎是首都。", "人口很多。"]),
        ("No final stop", ["No final stop"]),
        ("", []),
        ("  \n\t ", []),
        ("... --- !!!", []),
    ],
)
def test_split_sentences(text: str, expected: list[str]) -> None:
    assert texts(text) == expected


def test_spans_point_at_the_original_text() -> None:
    text = "  * One is here.  Two\r\nis there. \n\n3) Three. "
    sentences = split_sentences(text)
    assert len(sentences) == 3
    for sentence in sentences:
        assert text[sentence.span.start : sentence.span.end] == sentence.text
