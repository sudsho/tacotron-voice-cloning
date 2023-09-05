"""Text processing for Tacotron2.

Heavily inspired by NVIDIA's tacotron2 reference. Symbol set + cleaners.
"""
from .symbols import symbols
from .cleaners import english_cleaners

_symbol_to_id = {s: i for i, s in enumerate(symbols)}
_id_to_symbol = {i: s for i, s in enumerate(symbols)}


def text_to_sequence(text, cleaner_names=("english_cleaners",)):
    seq = []
    cleaned = text
    for name in cleaner_names:
        if name == "english_cleaners":
            cleaned = english_cleaners(cleaned)
    for ch in cleaned:
        if ch in _symbol_to_id:
            seq.append(_symbol_to_id[ch])
    return seq


def sequence_to_text(seq):
    return "".join(_id_to_symbol.get(i, "") for i in seq)
