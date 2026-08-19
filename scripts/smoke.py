"""Offline CPU smoke test for tacotron-voice-cloning.

Proves the text -> mel seq2seq pipeline runs end to end with no downloads, no
GPU, no audio dataset, and no pretrained checkpoints. It exercises the same
Tacotron2 code (encoder + location-sensitive attention decoder + postnet) that
the full model uses, only at a tiny size on deterministic synthetic data.

What it does:
  1. text normalization + char tokenizer round trip
  2. mel / audio plumbing: numpy mel-spectrogram + WAV writer shapes
  3. builds a TINY Tacotron2 and trains a few steps on synthetic
     (char-sequence -> synthetic-mel) pairs; asserts the mel loss decreases
  4. runs inference and checks the produced mel has the right shape

What it deliberately does NOT do (needs a GPU + dataset + downloads):
  - load the real full-size Tacotron2
  - download / run the WaveGlow vocoder (torch.hub) for real audio
  - read a real LJSpeech-style audio dataset

Run:
    python scripts/smoke.py
"""
import os
import sys
import tempfile

import numpy as np
import torch

# make "src" importable when run as a plain script from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.audio import MelSpectrogram
from src.audio_io import write_wav
from src.data import collate_fn
from src.model import Tacotron2, Tacotron2Loss
from src.text import symbols, text_to_sequence, sequence_to_text
from src.utils import set_seed


N_MELS = 16
MAX_STEPS = 40


def check(label, ok):
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {label}")
    if not ok:
        raise SystemExit(f"smoke failed at: {label}")


def step_text():
    print("[1/4] text normalization + tokenizer")
    seq = text_to_sequence("Hello world.")
    check("text_to_sequence returns ids", len(seq) > 0)
    check("round trip preserves text", sequence_to_text(seq) == "hello world.")
    # normalization: casing, abbreviations, unicode -> ascii, whitespace
    norm = sequence_to_text(text_to_sequence("Dr.  Smith\tsaid  hi"))
    check("abbreviation expanded", "doctor" in norm)
    check("whitespace collapsed / tab dropped", "\t" not in norm and "  " not in norm)
    check("empty text -> empty sequence", text_to_sequence("") == [])
    return len(seq)


def step_audio_plumbing():
    print("[2/4] mel / audio plumbing shapes")
    sr = 22050
    t = np.linspace(0, 1.0, sr, endpoint=False)
    wav = (0.5 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    mel = MelSpectrogram(sample_rate=sr, n_mels=80)(wav)
    check("mel has 80 channels", mel.shape[0] == 80)
    check("mel frame count ~ samples/hop", abs(mel.shape[1] - (sr // 256 + 1)) <= 2)
    check("mel is finite", bool(np.isfinite(mel).all()))

    # WAV writer plumbing (stdlib fallback when soundfile is absent)
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "smoke.wav")
        write_wav(out, wav, sr)
        size = os.path.getsize(out)
    check("wav file written and non-trivial", size > 44)


def make_synthetic_batch(seed=0):
    """Deterministic (char-sequence -> synthetic-mel) training pairs.

    The mel is a smooth function of the character ids, so there is a real
    text -> mel association for the tiny model to learn.
    """
    phrases = [
        "hello world.",
        "voice cloning is fun.",
        "the quick brown fox.",
        "text to speech smoke.",
    ]
    samples = []
    for i, phrase in enumerate(phrases):
        ids = text_to_sequence(phrase)
        text = torch.LongTensor(ids)
        n_frames = 6 + 2 * len(ids)  # mel length grows with text length
        pos = np.arange(n_frames)[None, :]
        chan = np.arange(N_MELS)[:, None]
        base = (sum(ids) % 7) * 0.3 + i * 0.2
        mel = np.sin(0.15 * chan + 0.2 * pos + base).astype(np.float32)
        samples.append((text, torch.from_numpy(mel)))
    return collate_fn(samples)


def tiny_model():
    return Tacotron2(
        n_symbols=len(symbols),
        embedding_dim=32,
        n_mel_channels=N_MELS,
        encoder_n_convolutions=1,
        encoder_kernel_size=5,
        decoder_rnn_dim=64,
        prenet_dim=16,
        attention_dim=16,
        attention_location_n_filters=8,
        attention_location_kernel_size=7,
        postnet_embedding_dim=32,
        postnet_kernel_size=5,
        postnet_n_convolutions=2,
        max_decoder_steps=MAX_STEPS,
    )


def step_train():
    print("[3/4] tiny Tacotron2 trains on synthetic text->mel pairs")
    set_seed(0)
    device = torch.device("cpu")
    model = tiny_model().to(device)
    criterion = Tacotron2Loss()
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)

    text, text_len, mel, gate, mel_len = make_synthetic_batch()
    text, mel, gate = text.to(device), mel.to(device), gate.to(device)

    model.train()
    losses = []
    for _ in range(150):
        optim.zero_grad()
        out = model(text, text_len, mel, mel_len)
        loss = criterion(out, (mel, gate))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        losses.append(loss.item())

    first = sum(losses[:10]) / 10
    last = sum(losses[-10:]) / 10
    print(f"        loss: start={first:.4f}  end={last:.4f}  "
          f"drop={(1 - last / first) * 100:.1f}%")
    check("all losses finite", all(np.isfinite(l) for l in losses))
    check("mel loss decreased", last < first * 0.8)
    return model


def step_inference(model):
    print("[4/4] inference produces a mel of the right shape")
    model.eval()
    ids = text_to_sequence("hello.")
    seq = torch.LongTensor(ids).unsqueeze(0)
    with torch.no_grad():
        mel_out, mel_post, gate_out, align = model.inference(seq)
    check("postnet mel has N_MELS channels", mel_post.shape[1] == N_MELS)
    check("batch dim is 1", mel_post.shape[0] == 1)
    check("time dim within max_decoder_steps",
          1 <= mel_post.shape[2] <= MAX_STEPS)
    check("alignment covers input length", align.shape[-1] == len(ids))
    print(f"        inference mel shape: {tuple(mel_post.shape)} "
          f"(n_mels={N_MELS}, T<= {MAX_STEPS})")


def main():
    print("=" * 64)
    print("tacotron-voice-cloning :: offline CPU smoke")
    print("=" * 64)
    step_text()
    step_audio_plumbing()
    model = step_train()
    step_inference(model)
    print("-" * 64)
    print("SMOKE OK: text -> tokens -> tiny Tacotron2 -> mel pipeline runs offline")
    print("(real audio quality needs a GPU + audio dataset + WaveGlow vocoder)")


if __name__ == "__main__":
    main()
