"""tests for the metadata parser + filelist writer."""
import os
from pathlib import Path

import pytest

from src.preprocess import parse_metadata, write_filelist


def test_parse_basic(tmp_path):
    p = tmp_path / "metadata.csv"
    p.write_text(
        "LJ001-0001|Printing in the only sense|Printing in the only sense\n"
        "LJ001-0002|And it is also|And it is also\n",
        encoding="utf-8",
    )
    rows = parse_metadata(str(p))
    assert len(rows) == 2
    assert rows[0] == ("LJ001-0001", "Printing in the only sense")


def test_parse_skips_blank(tmp_path):
    p = tmp_path / "metadata.csv"
    p.write_text(
        "LJ001-0001|hi|hi\n"
        "\n"
        "   \n"
        "LJ001-0002|bye|bye\n",
        encoding="utf-8",
    )
    rows = parse_metadata(str(p))
    assert len(rows) == 2


def test_parse_skips_malformed(tmp_path):
    p = tmp_path / "metadata.csv"
    p.write_text(
        "LJ001-0001|ok\n"
        "no_pipe_here\n"
        "|missing-id|nope\n"
        "LJ001-0002|good|good\n",
        encoding="utf-8",
    )
    rows = parse_metadata(str(p))
    ids = [uid for uid, _ in rows]
    assert "LJ001-0001" in ids
    assert "LJ001-0002" in ids


def test_handles_crlf(tmp_path):
    p = tmp_path / "metadata.csv"
    p.write_bytes(b"LJ001-0001|hi|hi\r\nLJ001-0002|bye|bye\r\n")
    rows = parse_metadata(str(p))
    assert rows[0][1] == "hi"
    # no carriage return leaking in
    assert "\r" not in rows[0][1]


def test_write_filelist_roundtrip(tmp_path):
    out = tmp_path / "fl.txt"
    write_filelist([("a/b.npy", "hello"), ("c/d.npy", "world")], str(out))
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "a/b.npy|hello"
    assert lines[1] == "c/d.npy|world"
