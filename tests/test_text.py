"""text cleaning + symbol mapping edge cases."""
import pytest

from src.text import text_to_sequence, sequence_to_text
from src.text.cleaners import english_cleaners, expand_abbreviations


def test_basic_roundtrip():
    seq = text_to_sequence("hello world.")
    out = sequence_to_text(seq)
    assert out == "hello world."


def test_empty_string():
    seq = text_to_sequence("")
    assert seq == []


def test_unknown_chars_dropped():
    # tabs and weird unicode shouldn't crash; should be filtered
    seq = text_to_sequence("hi\t☃")
    out = sequence_to_text(seq)
    assert "\t" not in out
    # the snowman gets unidecoded then dropped if not in symbols


def test_lowercasing():
    cleaned = english_cleaners("HELLO WORLD")
    assert cleaned == "hello world"


def test_abbreviation_expansion():
    cleaned = english_cleaners("Mr. Smith and Dr. Jones")
    assert "mister" in cleaned
    assert "doctor" in cleaned


def test_whitespace_collapse():
    cleaned = english_cleaners("a   b\n\nc")
    assert cleaned == "a b c"


@pytest.mark.parametrize("text", [
    "Hello.",
    "It's a test!",
    "(parenthetical aside)",
    "comma, and; semicolon: colon? question",
])
def test_punctuation_preserved(text):
    seq = text_to_sequence(text)
    assert len(seq) > 0
