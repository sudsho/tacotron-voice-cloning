"""LJSpeech-style dataset.

Reads a filelist of (mel_path|text), returns (text_ids, mel) pairs.
Collate fn pads variable length sequences.
"""
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from .text import text_to_sequence


class LJSpeechMelDataset(Dataset):
    def __init__(self, filelist_path, cleaners=("english_cleaners",)):
        self.entries = []
        with open(filelist_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("|")
                if len(parts) < 2:
                    continue
                mel_path, text = parts[0], parts[-1]
                self.entries.append((mel_path, text))
        self.cleaners = cleaners

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        mel_path, text = self.entries[idx]
        text_ids = torch.LongTensor(text_to_sequence(text, self.cleaners))
        mel = torch.from_numpy(np.load(mel_path)).float()
        return text_ids, mel


def collate_fn(batch):
    """Pad text seqs and mel seqs in a batch.

    Returns:
        text_padded: [B, max_text_len]
        text_lengths: [B]
        mel_padded: [B, n_mels, max_mel_len]
        gate_padded: [B, max_mel_len]
        mel_lengths: [B]
    """
    # sort by text length descending (helps with packed sequences).
    # tiebreak by mel length so equal-length text samples have a stable order.
    batch = sorted(batch, key=lambda x: (-x[0].size(0), -x[1].size(1)))

    if len(batch) == 0:
        raise ValueError("collate_fn got empty batch")

    max_text = max(x[0].size(0) for x in batch)
    n_mels = batch[0][1].size(0)
    max_mel = max(x[1].size(1) for x in batch)
    B = len(batch)

    text_padded = torch.zeros(B, max_text, dtype=torch.long)
    text_lengths = torch.zeros(B, dtype=torch.long)
    mel_padded = torch.zeros(B, n_mels, max_mel)
    gate_padded = torch.zeros(B, max_mel)
    mel_lengths = torch.zeros(B, dtype=torch.long)

    for i, (text, mel) in enumerate(batch):
        t_len = text.size(0)
        m_len = mel.size(1)
        if t_len == 0:
            raise ValueError(f"sample {i}: empty text sequence")
        if m_len == 0:
            raise ValueError(f"sample {i}: empty mel sequence")
        text_padded[i, :t_len] = text
        text_lengths[i] = t_len
        mel_padded[i, :, :m_len] = mel
        # gate target: 1 only at the last frame (and beyond when padded)
        gate_padded[i, m_len - 1:] = 1.0
        mel_lengths[i] = m_len

    return text_padded, text_lengths, mel_padded, gate_padded, mel_lengths
