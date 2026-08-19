"""text cleaners (lowercase, expand abbreviations, basic normalization)."""
import re
import unicodedata

try:
    from unidecode import unidecode
except Exception:
    # offline fallback: no unidecode installed. Do a best-effort ASCII
    # transliteration with the stdlib. Accented latin letters decompose to
    # their base form; anything still non-ASCII (emoji, CJK, symbols) is
    # dropped. Good enough for the english symbol set used here.
    def unidecode(text):
        normalized = unicodedata.normalize("NFKD", text)
        return normalized.encode("ascii", "ignore").decode("ascii")


_whitespace_re = re.compile(r"\s+")

_abbreviations = [
    (re.compile(r"\b%s\." % a, re.IGNORECASE), b)
    for a, b in [
        ("mrs", "misess"),
        ("mr", "mister"),
        ("dr", "doctor"),
        ("st", "saint"),
        ("co", "company"),
        ("jr", "junior"),
        ("ltd", "limited"),
    ]
]


def lowercase(text):
    return text.lower()


def collapse_whitespace(text):
    return re.sub(_whitespace_re, " ", text)


def convert_to_ascii(text):
    return unidecode(text)


def expand_abbreviations(text):
    for r, repl in _abbreviations:
        text = r.sub(repl, text)
    return text


def english_cleaners(text):
    text = convert_to_ascii(text)
    text = lowercase(text)
    text = expand_abbreviations(text)
    text = collapse_whitespace(text)
    return text
