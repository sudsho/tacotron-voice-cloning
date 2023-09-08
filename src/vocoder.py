"""WaveGlow vocoder loader.

WaveGlow is the flow-based vocoder originally paired with NVIDIA's
tacotron2 release. We load a pretrained checkpoint via torch.hub for
quick experiments. If the user prefers HiFi-GAN they can swap this out.
"""
import torch


def load_waveglow(ckpt_path=None, device="cpu"):
    """Load a pretrained WaveGlow.

    If ckpt_path is provided, load from disk; otherwise pull from torch.hub.
    """
    if ckpt_path is not None:
        wg = torch.load(ckpt_path, map_location=device)
        if isinstance(wg, dict) and "model" in wg:
            wg = wg["model"]
    else:
        # torch.hub mirror of NVIDIA WaveGlow
        wg = torch.hub.load(
            "NVIDIA/DeepLearningExamples:torchhub",
            "nvidia_waveglow", model_math="fp32",
        )
    wg = wg.remove_weightnorm(wg) if hasattr(wg, "remove_weightnorm") else wg
    wg = wg.to(device).eval()
    return wg


@torch.no_grad()
def mel_to_audio(waveglow, mel, sigma=0.666, denoiser_strength=0.0):
    """Run WaveGlow on a mel spectrogram.

    Args:
        mel: tensor [1, n_mels, T]
    Returns:
        wav: tensor [T_audio]
    """
    audio = waveglow.infer(mel, sigma=sigma)
    if denoiser_strength > 0:
        try:
            from .denoiser import Denoiser
            denoiser = Denoiser(waveglow).to(mel.device)
            audio = denoiser(audio, strength=denoiser_strength)[:, 0]
        except Exception:
            pass
    return audio.squeeze().cpu()
