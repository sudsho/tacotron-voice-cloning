"""mel-spectrogram extraction wrapper.

Uses librosa for STFT + mel filter bank. Numbers (n_fft, hop, mel bins, fmin/fmax)
follow the standard tacotron2 setup (1024/256/80, 0..8kHz).
"""
import numpy as np
import librosa
import torch


class MelSpectrogram:
    def __init__(self, sample_rate=22050, n_fft=1024, hop_length=256,
                 win_length=1024, n_mels=80, fmin=0.0, fmax=8000.0):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax
        self._mel_basis = librosa.filters.mel(
            sr=sample_rate, n_fft=n_fft, n_mels=n_mels,
            fmin=fmin, fmax=fmax,
        )

    def __call__(self, wav):
        if isinstance(wav, torch.Tensor):
            wav = wav.detach().cpu().numpy()
        spec = librosa.stft(
            wav, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.win_length, window="hann", center=True,
            pad_mode="reflect",
        )
        mag = np.abs(spec)
        mel = np.dot(self._mel_basis, mag)
        # log magnitude with min clamp (tacotron2 uses dynamic range compression)
        mel = np.log(np.clip(mel, a_min=1e-5, a_max=None))
        return mel.astype(np.float32)

    def to_tensor(self, wav):
        return torch.from_numpy(self.__call__(wav))


def dynamic_range_compression(x, C=1, clip_val=1e-5):
    return np.log(np.clip(x, a_min=clip_val, a_max=None) * C)


def dynamic_range_decompression(x, C=1):
    return np.exp(x) / C
