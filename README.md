# tacotron-voice-cloning

Voice cloning playground built on Tacotron2 + WaveGlow. Fine-tune a pretrained
NVIDIA Tacotron2 checkpoint on a small custom audio set, then synthesize speech
from arbitrary text via a Gradio demo or a FastAPI endpoint.

> **Not for clinical use, identity-spoofing, or impersonation.** This repo is a
> personal learning project. Only use it with audio you have explicit consent
> to clone, and never with the intent to deceive anyone about who is speaking.

## Quick start (runs offline)

No downloads, no GPU, no audio dataset, no pretrained weights. The smoke exercises
the real Tacotron2 code (encoder + location-sensitive attention decoder + postnet)
at a tiny size on deterministic synthetic text -> mel pairs, trains a few steps so
the mel loss drops, and runs inference to produce a mel of the right shape. It only
needs torch, numpy and pyyaml (all part of a normal PyTorch install).

```bash
python scripts/smoke.py     # or: make smoke
```

Real output:

```
================================================================
tacotron-voice-cloning :: offline CPU smoke
================================================================
[1/4] text normalization + tokenizer
  [PASS] text_to_sequence returns ids
  [PASS] round trip preserves text
  [PASS] abbreviation expanded
  [PASS] whitespace collapsed / tab dropped
  [PASS] empty text -> empty sequence
[2/4] mel / audio plumbing shapes
  [PASS] mel has 80 channels
  [PASS] mel frame count ~ samples/hop
  [PASS] mel is finite
  [PASS] wav file written and non-trivial
[3/4] tiny Tacotron2 trains on synthetic text->mel pairs
        loss: start=2.8796  end=1.2773  drop=55.6%
  [PASS] all losses finite
  [PASS] mel loss decreased
[4/4] inference produces a mel of the right shape
  [PASS] postnet mel has N_MELS channels
  [PASS] batch dim is 1
  [PASS] time dim within max_decoder_steps
  [PASS] alignment covers input length
        inference mel shape: (1, 16, 38) (n_mels=16, T<= 40)
----------------------------------------------------------------
SMOKE OK: text -> tokens -> tiny Tacotron2 -> mel pipeline runs offline
(real audio quality needs a GPU + audio dataset + WaveGlow vocoder)
```

Tests:

```bash
pytest -q
# 37 passed
```

### What the offline smoke skips (and what the real thing adds)

The smoke stops at the mel spectrogram. To get real cloned speech you need the
parts that require a GPU, an audio dataset, and a download:

- the full-size Tacotron2 (512-dim encoder, 1024-dim decoder, 80 mel bins) trained
  on real audio for many epochs, not a 16-bin tiny net trained for a few steps
- an LJSpeech-style audio dataset (`make preprocess` turns wavs into mel `.npy`)
- the WaveGlow vocoder (pulled via `torch.hub`) to turn a mel into a waveform
- `librosa` / `soundfile` for real audio decode + WAV encode (the offline path
  falls back to a numpy STFT + a stdlib `wave` writer when they are absent)

## what's in here

- preprocess script that extracts log-mel spectrograms (librosa, 80 mels, 22.05kHz)
- Tacotron2 model code (encoder + location-sensitive attention decoder + postnet)
- training loop with TensorBoard logging and pretrained-checkpoint warm start
- WaveGlow vocoder loader (via torch.hub or local checkpoint)
- Gradio demo (`gradio_app.py`) for quick browser-based TTS
- FastAPI service exposing `/tts` (returns audio/wav) and `/health`
- pytest unit + edge-case tests
- Dockerfile + docker-compose for the api/demo

## stack

- Python 3.10
- PyTorch 2.0
- librosa 0.10 for audio
- gradio 3.x for the demo
- fastapi + uvicorn for the api
- pretrained tacotron2 + WaveGlow weights from the NVIDIA NGC release

## setup

```bash
pip install -r requirements.txt
```

Drop an LJSpeech-style metadata file at `data/metadata.csv` with rows like
`LJ001-0001|<text>|<text>` and the corresponding `*.wav` files under
`data/wavs/`. For voice cloning, point this at a small custom dataset (a few
minutes of clean speech is enough to start fine-tuning from a pretrained
checkpoint).

```bash
make preprocess
make train      # set cfg.train.pretrained to start from an NVIDIA checkpoint
make synth      # one-off inference to outputs/sample.wav
make app        # gradio demo on :7860
make api        # fastapi on :8000
make test
```

## docker

```bash
docker compose up api      # fastapi
docker compose up gradio   # browser demo
```

## endpoints

- `GET  /health`  -> `{"status": "ok", "device": "cpu", "checkpoint_loaded": ...}`
- `POST /tts`     -> body `{"text": "...", "denoiser_strength": 0.0}` returns `audio/wav`

## status

Working: preprocess, training loop, synthesis, gradio demo, api.

Known rough edges:
- WaveGlow torch.hub call sometimes needs a manual checkpoint pin
- `max_decoder_steps` may need to be raised for long sentences
- attention can stall on out-of-distribution text; usually fine after a few epochs of fine-tuning

## responsible use

This project is a research / learning artifact. Do not use it for:
- creating audio that impersonates a real person without their consent
- producing audio for clinical, legal, financial, or identity-verification contexts
- generating misleading or harmful content

If you're not sure, don't.

## license

MIT. See `LICENSE`.
