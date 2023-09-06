"""audio preprocessing.

Resamples wav files to 22.05kHz, computes mel-spectrograms,
and aligns them with transcripts.

Expects an LJSpeech-style metadata file:
    LJ001-0001|Printing, in the only sense ...|Printing, in the only sense ...

For each row, we will write a precomputed mel as .npy under data/processed/.
"""
import argparse
import os

import numpy as np
import librosa

from .utils import load_config, get_logger, ensure_dir


log = get_logger("preprocess")


def load_wav(path, target_sr=22050):
    wav, sr = librosa.load(path, sr=target_sr)
    return wav.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    log.info("loaded config: sr=%d", cfg["audio"]["sample_rate"])
    # TODO: iterate metadata, write mels


if __name__ == "__main__":
    main()
