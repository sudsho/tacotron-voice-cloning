"""training / fine-tuning script.

By default this script can pick up an NVIDIA tacotron2 checkpoint
(via cfg.train.pretrained) and continue training on a smaller custom
audio set. Useful for quick voice-cloning experiments without training
from scratch.
"""
import argparse
import os
import time

import torch
from torch.utils.data import DataLoader

from .data import LJSpeechMelDataset, collate_fn
from .model import Tacotron2, Tacotron2Loss
from .text import symbols
from .utils import load_config, set_seed, get_logger, ensure_dir, device_auto


log = get_logger("train")


def build_model(cfg):
    model = Tacotron2(
        n_symbols=len(symbols.symbols) if hasattr(symbols, "symbols") else 0,
        embedding_dim=cfg["model"]["embedding_dim"],
        n_mel_channels=cfg["audio"]["n_mel_channels"],
        encoder_n_convolutions=cfg["model"]["encoder_n_convolutions"],
        encoder_kernel_size=cfg["model"]["encoder_kernel_size"],
        decoder_rnn_dim=cfg["model"]["decoder_rnn_dim"],
        prenet_dim=cfg["model"]["prenet_dim"],
        attention_dim=cfg["model"]["attention_dim"],
        attention_location_n_filters=cfg["model"]["attention_location_n_filters"],
        attention_location_kernel_size=cfg["model"]["attention_location_kernel_size"],
        postnet_embedding_dim=cfg["model"]["postnet_embedding_dim"],
        postnet_kernel_size=cfg["model"]["postnet_kernel_size"],
        postnet_n_convolutions=cfg["model"]["postnet_n_convolutions"],
        n_frames_per_step=cfg["model"]["n_frames_per_step"],
        gate_threshold=cfg["model"]["gate_threshold"],
        p_attention_dropout=cfg["model"]["p_attention_dropout"],
        p_decoder_dropout=cfg["model"]["p_decoder_dropout"],
        max_decoder_steps=cfg["model"]["max_decoder_steps"],
    )
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["train"]["seed"])
    device = device_auto()

    train_ds = LJSpeechMelDataset(cfg["dataset"]["filelist_train"])
    train_loader = DataLoader(
        train_ds, batch_size=cfg["train"]["batch_size"],
        shuffle=True, collate_fn=collate_fn, num_workers=2, pin_memory=True,
    )

    # TODO: build model + optimizer + train loop


if __name__ == "__main__":
    main()
