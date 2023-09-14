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
from torch.utils.tensorboard import SummaryWriter

from .data import LJSpeechMelDataset, collate_fn
from .model import Tacotron2, Tacotron2Loss
from .text import symbols
from .utils import load_config, set_seed, get_logger, ensure_dir, device_auto


log = get_logger("train")


def build_model(cfg):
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
        p_attention_dropout=cfg["model"]["p_attention_dropout"],
        p_decoder_dropout=cfg["model"]["p_decoder_dropout"],
        max_decoder_steps=cfg["model"]["max_decoder_steps"],
    )
    return model


def maybe_load_pretrained(model, ckpt_path):
    if not ckpt_path:
        return 0
    if not os.path.exists(ckpt_path):
        log.warning("pretrained path not found: %s", ckpt_path)
        return 0
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    # strip "module." if checkpoint was saved from DataParallel
    state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    log.info("loaded pretrained: missing=%d unexpected=%d", len(missing), len(unexpected))
    return 1


def train_one_epoch(model, loader, optim, criterion, device, grad_clip=1.0,
                    writer=None, global_step=0):
    model.train()
    losses = []
    for text, text_len, mel, gate, mel_len in loader:
        text = text.to(device)
        text_len = text_len.to(device)
        mel = mel.to(device)
        gate = gate.to(device)

        optim.zero_grad()
        out = model(text, text_len, mel, mel_len)
        loss = criterion(out, (mel, gate))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optim.step()

        losses.append(loss.item())
        if writer is not None:
            writer.add_scalar("train/loss", loss.item(), global_step)
        global_step += 1
    return sum(losses) / max(1, len(losses)), global_step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["train"]["seed"])
    device = device_auto()
    log.info("device=%s", device)

    train_ds = LJSpeechMelDataset(cfg["dataset"]["filelist_train"])
    train_loader = DataLoader(
        train_ds, batch_size=cfg["train"]["batch_size"],
        shuffle=True, collate_fn=collate_fn, num_workers=2, pin_memory=True,
    )

    model = build_model(cfg).to(device)
    maybe_load_pretrained(model, cfg["train"].get("pretrained"))

    optim = torch.optim.Adam(
        model.parameters(),
        lr=cfg["train"]["learning_rate"],
        weight_decay=cfg["train"]["weight_decay"],
    )
    criterion = Tacotron2Loss()

    ensure_dir(cfg["train"]["checkpoint_dir"])
    writer = SummaryWriter(cfg["train"]["log_dir"])

    global_step = 0
    for epoch in range(cfg["train"]["epochs"]):
        t0 = time.time()
        avg_loss, global_step = train_one_epoch(
            model, train_loader, optim, criterion, device,
            grad_clip=cfg["train"]["grad_clip_thresh"],
            writer=writer, global_step=global_step,
        )
        dt = time.time() - t0
        log.info("epoch %d  loss=%.4f  time=%.1fs", epoch, avg_loss, dt)
        ckpt_path = os.path.join(cfg["train"]["checkpoint_dir"], f"epoch_{epoch:04d}.pt")
        torch.save(model.state_dict(), ckpt_path)


if __name__ == "__main__":
    main()
