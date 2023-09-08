"""text -> mel -> waveform inference.

Run on a single sentence:
    python -m src.synthesize --config configs/default.yaml --text "Hello world."
"""
import argparse
import os

import numpy as np
import torch
import soundfile as sf

from .text import text_to_sequence
from .utils import load_config, get_logger, ensure_dir, device_auto


log = get_logger("synth")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", default="outputs/sample.wav")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = device_auto()
    ensure_dir(os.path.dirname(args.out) or ".")

    # TODO: load tacotron2 + waveglow, synthesize, write wav
    log.info("text: %s", args.text)
    log.info("(synthesis not wired yet)")


if __name__ == "__main__":
    main()
