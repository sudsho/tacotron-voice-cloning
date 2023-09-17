"""FastAPI service exposing /tts.

Run:
    uvicorn src.api.main:app --reload --port 8000

POST /tts {"text": "hello world"}  -> audio/wav stream
"""
import io
import os

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from .schemas import TTSRequest, HealthResponse
from ..synthesize import load_tacotron, synthesize
from ..utils import load_config, get_logger, device_auto, set_seed
from ..vocoder import load_waveglow


CFG_PATH = os.environ.get("TACO_CONFIG", "configs/default.yaml")
CKPT_PATH = os.environ.get("TACO_CKPT", "checkpoints/tacotron2.pt")

log = get_logger("api")
cfg = load_config(CFG_PATH)
device = device_auto()

app = FastAPI(title="tacotron-voice-cloning", version="0.1.0")

_TACO = None
_WG = None


def _ensure_loaded():
    global _TACO, _WG
    if _TACO is None:
        if not os.path.exists(CKPT_PATH):
            raise HTTPException(503, f"checkpoint missing: {CKPT_PATH}")
        _TACO = load_tacotron(CKPT_PATH, cfg, device)
    if _WG is None:
        _WG = load_waveglow(cfg["inference"].get("waveglow_path"), device=device)


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        device=str(device),
        checkpoint_loaded=os.path.exists(CKPT_PATH),
    )


@app.post("/tts")
def tts(req: TTSRequest):
    _ensure_loaded()
    if req.seed is not None:
        set_seed(req.seed)
    audio = synthesize(
        req.text, _TACO, _WG,
        sample_rate=cfg["audio"]["sample_rate"],
        denoiser_strength=req.denoiser_strength,
        device=device,
    )
    buf = io.BytesIO()
    sf.write(buf, audio, cfg["audio"]["sample_rate"], format="WAV")
    buf.seek(0)
    return StreamingResponse(buf, media_type="audio/wav")
