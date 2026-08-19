"""audio preprocessing.

Resamples wav files to 22.05kHz, computes mel-spectrograms,
and aligns them with transcripts.

Expects an LJSpeech-style metadata file:
    LJ001-0001|Printing, in the only sense ...|Printing, in the only sense ...

For each row we write a precomputed mel as .npy under data/processed/mels/.
A filelist (path|text) is written for the dataset loader.
"""
import argparse
import os
from pathlib import Path

import numpy as np

from .audio import MelSpectrogram
from .utils import load_config, get_logger, ensure_dir


log = get_logger("preprocess")


def load_wav(path, target_sr=22050):
    # librosa is only needed to decode real audio files. It is imported lazily
    # so the metadata/filelist plumbing (and the offline smoke) runs without it.
    import librosa
    wav, _ = librosa.load(path, sr=target_sr)
    return wav.astype(np.float32)


def parse_metadata(metadata_path):
    rows = []
    with open(metadata_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            parts = line.split("|")
            if len(parts) < 2:
                continue
            uid = parts[0].strip()
            text = parts[-1].strip()
            if not uid or not text:
                continue
            rows.append((uid, text))
    return rows


def write_filelist(rows, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        for mel_path, text in rows:
            f.write(f"{mel_path}|{text}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--metadata", default="data/metadata.csv")
    ap.add_argument("--wavs", default="data/wavs")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--val-frac", type=float, default=0.05)
    args = ap.parse_args()

    cfg = load_config(args.config)
    sr = cfg["audio"]["sample_rate"]

    mel_extractor = MelSpectrogram(
        sample_rate=sr,
        n_fft=cfg["audio"]["filter_length"],
        hop_length=cfg["audio"]["hop_length"],
        win_length=cfg["audio"]["win_length"],
        n_mels=cfg["audio"]["n_mel_channels"],
        fmin=cfg["audio"]["mel_fmin"],
        fmax=cfg["audio"]["mel_fmax"],
    )

    out_dir = ensure_dir(args.out)
    mels_dir = ensure_dir(os.path.join(out_dir, "mels"))
    filelists_dir = ensure_dir("data/filelists")

    rows = parse_metadata(args.metadata)
    log.info("found %d rows in metadata", len(rows))

    out_rows = []
    for uid, text in rows:
        wav_path = os.path.join(args.wavs, f"{uid}.wav")
        if not os.path.exists(wav_path):
            log.warning("skip missing wav: %s", wav_path)
            continue
        wav = load_wav(wav_path, target_sr=sr)
        mel = mel_extractor(wav)
        mel_path = os.path.join(mels_dir, f"{uid}.npy")
        np.save(mel_path, mel)
        out_rows.append((mel_path, text))

    log.info("wrote %d mels", len(out_rows))

    if not out_rows:
        log.error("no usable rows; check that wav files exist under %s", args.wavs)
        return

    # deterministic shuffle so the split is reproducible
    import random
    rng = random.Random(cfg["train"].get("seed", 1234))
    rng.shuffle(out_rows)

    n_val = max(1, int(len(out_rows) * args.val_frac))
    val_rows = out_rows[:n_val]
    train_rows = out_rows[n_val:]
    write_filelist(train_rows, os.path.join(filelists_dir, "train.txt"))
    write_filelist(val_rows, os.path.join(filelists_dir, "val.txt"))
    log.info("filelists written: train=%d, val=%d", len(train_rows), len(val_rows))


if __name__ == "__main__":
    main()
