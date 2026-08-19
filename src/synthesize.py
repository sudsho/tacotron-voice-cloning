"""text -> mel -> waveform inference.

Run on a single sentence:
    python -m src.synthesize --config configs/default.yaml --text "Hello world."
"""
import argparse
import os

import numpy as np
import torch

from .audio_io import write_wav
from .model import Tacotron2
from .text import text_to_sequence, symbols
from .utils import load_config, get_logger, ensure_dir, device_auto
from .vocoder import load_waveglow, mel_to_audio


log = get_logger("synth")


def load_tacotron(ckpt_path, cfg, device):
    model = Tacotron2(
        n_symbols=len(symbols),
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
        max_decoder_steps=cfg["model"]["max_decoder_steps"],
    ).to(device).eval()
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    return model


@torch.no_grad()
def synthesize(text, tacotron, waveglow, sample_rate=22050,
               denoiser_strength=0.0, device="cpu"):
    seq = text_to_sequence(text)
    if len(seq) == 0:
        # avoid feeding an empty tensor into the encoder
        raise ValueError("text contains no synthesizable symbols")
    seq = torch.LongTensor(seq).unsqueeze(0).to(device)
    _, mel_postnet, _, _ = tacotron.inference(seq)
    audio = mel_to_audio(waveglow, mel_postnet, denoiser_strength=denoiser_strength)
    return audio.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--text", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="outputs/sample.wav")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = device_auto()
    ensure_dir(os.path.dirname(args.out) or ".")

    tacotron = load_tacotron(args.checkpoint, cfg, device)
    waveglow = load_waveglow(cfg["inference"].get("waveglow_path"), device=device)

    log.info("synthesizing: %s", args.text)
    audio = synthesize(
        args.text, tacotron, waveglow,
        sample_rate=cfg["audio"]["sample_rate"],
        denoiser_strength=cfg["inference"]["denoiser_strength"],
        device=device,
    )
    write_wav(args.out, audio, cfg["audio"]["sample_rate"])
    log.info("wrote %s (%.2fs)", args.out, len(audio) / cfg["audio"]["sample_rate"])


if __name__ == "__main__":
    main()
