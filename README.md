# tacotron-voice-cloning

Voice cloning playground built on Tacotron2 + WaveGlow. Fine-tune a pretrained
NVIDIA Tacotron2 checkpoint on a small custom audio set, then synthesize speech
from arbitrary text via a Gradio demo or a FastAPI endpoint.

> **Not for clinical use, identity-spoofing, or impersonation.** This repo is a
> personal learning project. Only use it with audio you have explicit consent
> to clone, and never with the intent to deceive anyone about who is speaking.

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
