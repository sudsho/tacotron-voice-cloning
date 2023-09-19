"""utility plots for debugging: alignment heatmap, mel viz."""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_alignment(alignment, out_path=None):
    """alignment: [T_out, T_in] numpy or torch tensor."""
    if hasattr(alignment, "detach"):
        alignment = alignment.detach().cpu().numpy()
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(alignment.T, aspect="auto", origin="lower",
                   interpolation="none")
    ax.set_xlabel("decoder step")
    ax.set_ylabel("encoder step")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        return out_path
    return fig


def plot_mel(mel, out_path=None, title="mel"):
    if hasattr(mel, "detach"):
        mel = mel.detach().cpu().numpy()
    if mel.ndim == 3:
        mel = mel[0]
    fig, ax = plt.subplots(figsize=(8, 3))
    im = ax.imshow(mel, aspect="auto", origin="lower", interpolation="none")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        return out_path
    return fig


def plot_loss_curve(losses, out_path=None):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(losses)
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        return out_path
    return fig
