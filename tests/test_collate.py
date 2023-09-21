"""tests for the dataset collate fn (padding logic)."""
import numpy as np
import pytest
import torch

from src.data import collate_fn


def _mk_sample(text_len, mel_len, n_mels=80):
    text = torch.arange(1, text_len + 1, dtype=torch.long)
    mel = torch.randn(n_mels, mel_len)
    return text, mel


def test_collate_padding_shapes():
    batch = [_mk_sample(5, 30), _mk_sample(7, 50), _mk_sample(3, 20)]
    text_p, text_l, mel_p, gate_p, mel_l = collate_fn(batch)
    assert text_p.shape == (3, 7)
    assert mel_p.shape == (3, 80, 50)
    assert gate_p.shape == (3, 50)


def test_collate_text_lengths_match():
    batch = [_mk_sample(5, 30), _mk_sample(7, 50)]
    _, text_l, _, _, mel_l = collate_fn(batch)
    # batch is sorted desc by text length, so text_l should be [7, 5]
    assert text_l.tolist() == [7, 5]
    assert sorted(mel_l.tolist(), reverse=True) == [50, 30] or \
        set(mel_l.tolist()) == {50, 30}


def test_gate_marks_end():
    batch = [_mk_sample(5, 30)]
    _, _, _, gate_p, _ = collate_fn(batch)
    # gate should be 1 from m_len-1 onwards
    assert gate_p[0, 28] == 0.0
    assert gate_p[0, 29] == 1.0


def test_single_sample_batch():
    batch = [_mk_sample(4, 25)]
    text_p, text_l, mel_p, gate_p, mel_l = collate_fn(batch)
    assert text_p.shape == (1, 4)
    assert mel_p.shape == (1, 80, 25)


def test_same_length_samples():
    """previously this raised because of how `sort` handles ties + numpy seed.
    repro by setting a fixed seed and using equal text lengths.
    """
    torch.manual_seed(0)
    batch = [_mk_sample(5, 20), _mk_sample(5, 30), _mk_sample(5, 25)]
    text_p, text_l, mel_p, _, _ = collate_fn(batch)
    assert text_p.shape == (3, 5)
    # all text lengths equal -> output stable
    assert all(t == 5 for t in text_l.tolist())
