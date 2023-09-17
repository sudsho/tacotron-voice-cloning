"""gradio demo: type text, hear synthesized audio in browser.

Usage:
    python gradio_app.py
"""
import os

import numpy as np
import torch
import gradio as gr

from src.synthesize import load_tacotron, synthesize
from src.text import text_to_sequence
from src.utils import load_config, get_logger, device_auto
from src.vocoder import load_waveglow


CFG_PATH = os.environ.get("TACO_CONFIG", "configs/default.yaml")
CKPT_PATH = os.environ.get("TACO_CKPT", "checkpoints/tacotron2.pt")

log = get_logger("gradio_app")
cfg = load_config(CFG_PATH)
device = device_auto()

# lazy-load on first call so the app starts even if checkpoints are missing
_TACO = None
_WG = None


def _ensure_loaded():
    global _TACO, _WG
    if _TACO is None:
        log.info("loading tacotron from %s", CKPT_PATH)
        _TACO = load_tacotron(CKPT_PATH, cfg, device)
    if _WG is None:
        log.info("loading waveglow")
        _WG = load_waveglow(cfg["inference"].get("waveglow_path"), device=device)


def tts(text):
    if not text.strip():
        return None
    _ensure_loaded()
    audio = synthesize(
        text, _TACO, _WG,
        sample_rate=cfg["audio"]["sample_rate"],
        denoiser_strength=cfg["inference"]["denoiser_strength"],
        device=device,
    )
    return (cfg["audio"]["sample_rate"], audio.astype(np.float32))


with gr.Blocks(title="Tacotron2 voice cloning") as demo:
    gr.Markdown(
        "## Tacotron2 voice cloning demo\n"
        "Type a sentence below and click Generate. "
        "Note: only use this with consent from the speaker whose voice "
        "the model was fine-tuned on."
    )
    with gr.Row():
        with gr.Column():
            txt = gr.Textbox(label="text", placeholder="hello, world.", lines=3)
            btn = gr.Button("Generate", variant="primary")
        with gr.Column():
            out = gr.Audio(label="output", type="numpy")
    btn.click(fn=tts, inputs=txt, outputs=out)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
