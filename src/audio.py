"""mel-spectrogram extraction wrapper.

Numbers (n_fft, hop, mel bins, fmin/fmax) follow the standard tacotron2 setup
(1024/256/80, 0..8kHz).

librosa is used when available. When it is not installed (offline / no-download
runs) we fall back to an equivalent numpy STFT + Slaney-style mel filter bank so
the audio plumbing still runs on CPU with only numpy. The filter-bank layout and
frame counts match librosa closely enough for the shape-oriented plumbing here.
"""
import numpy as np
import torch

try:
    import librosa
    _HAVE_LIBROSA = True
except Exception:
    librosa = None
    _HAVE_LIBROSA = False


def _hz_to_mel(hz):
    # Slaney mel scale (matches librosa htk=False default)
    hz = np.asarray(hz, dtype=np.float64)
    f_min = 0.0
    f_sp = 200.0 / 3
    mels = (hz - f_min) / f_sp
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    log_t = hz >= min_log_hz
    safe_hz = np.where(log_t, hz, min_log_hz)  # avoid log(0) in the unused branch
    mels = np.where(log_t, min_log_mel + np.log(safe_hz / min_log_hz) / logstep, mels)
    return mels


def _mel_to_hz(mel):
    mel = np.asarray(mel, dtype=np.float64)
    f_min = 0.0
    f_sp = 200.0 / 3
    freqs = f_min + f_sp * mel
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    log_t = mel >= min_log_mel
    freqs = np.where(log_t, min_log_hz * np.exp(logstep * (mel - min_log_mel)), freqs)
    return freqs


def _mel_filter_bank(sr, n_fft, n_mels, fmin, fmax):
    """Slaney-normalized triangular mel filter bank, shape [n_mels, 1+n_fft//2]."""
    n_freqs = 1 + n_fft // 2
    fft_freqs = np.linspace(0, sr / 2.0, n_freqs)
    mel_min = _hz_to_mel(fmin)
    mel_max = _hz_to_mel(fmax)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)

    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    fdiff = np.diff(hz_points)
    ramps = hz_points[:, None] - fft_freqs[None, :]
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    # Slaney normalization: area under each filter -> 1
    enorm = 2.0 / (hz_points[2:n_mels + 2] - hz_points[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


def _stft_mag(wav, n_fft, hop_length, win_length):
    """Magnitude STFT with centered reflect padding and a Hann window."""
    wav = np.asarray(wav, dtype=np.float32)
    win = np.hanning(win_length + 1)[:-1].astype(np.float32) if win_length > 1 \
        else np.ones(1, dtype=np.float32)
    if win_length < n_fft:
        pad_l = (n_fft - win_length) // 2
        win = np.pad(win, (pad_l, n_fft - win_length - pad_l))
    elif win_length > n_fft:
        win = win[:n_fft]

    pad = n_fft // 2
    if pad > 0:
        mode = "reflect" if wav.shape[0] > pad else "constant"
        wav = np.pad(wav, pad, mode=mode)
    if wav.shape[0] < n_fft:
        wav = np.pad(wav, (0, n_fft - wav.shape[0]))

    n_frames = 1 + (wav.shape[0] - n_fft) // hop_length
    frames = np.stack(
        [wav[i * hop_length:i * hop_length + n_fft] for i in range(n_frames)],
        axis=0,
    )
    spec = np.fft.rfft(frames * win[None, :], n=n_fft, axis=1)
    return np.abs(spec).T.astype(np.float32)  # [1+n_fft//2, n_frames]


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
        if _HAVE_LIBROSA:
            self._mel_basis = librosa.filters.mel(
                sr=sample_rate, n_fft=n_fft, n_mels=n_mels,
                fmin=fmin, fmax=fmax,
            )
        else:
            self._mel_basis = _mel_filter_bank(
                sample_rate, n_fft, n_mels, fmin, fmax,
            )

    def __call__(self, wav):
        if isinstance(wav, torch.Tensor):
            wav = wav.detach().cpu().numpy()
        if _HAVE_LIBROSA:
            spec = librosa.stft(
                wav, n_fft=self.n_fft, hop_length=self.hop_length,
                win_length=self.win_length, window="hann", center=True,
                pad_mode="reflect",
            )
            mag = np.abs(spec)
        else:
            mag = _stft_mag(wav, self.n_fft, self.hop_length, self.win_length)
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
