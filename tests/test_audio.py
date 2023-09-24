"""mel-spectrogram extractor edge cases."""
import numpy as np
import pytest

from src.audio import (
    MelSpectrogram,
    dynamic_range_compression,
    dynamic_range_decompression,
)


def test_mel_shape_matches_config():
    sr = 22050
    secs = 1.0
    wav = np.random.randn(int(sr * secs)).astype(np.float32)
    mel = MelSpectrogram(sample_rate=sr)(wav)
    assert mel.shape[0] == 80
    # T frames ~ ceil(samples / hop)
    expected = int(np.ceil(len(wav) / 256)) + 1
    assert abs(mel.shape[1] - expected) <= 2


def test_silent_input_doesnt_blow_up():
    wav = np.zeros(22050, dtype=np.float32)
    mel = MelSpectrogram()(wav)
    # log-mel of silence should be at the clamp floor, not -inf
    assert np.isfinite(mel).all()
    assert mel.min() >= np.log(1e-5) - 1e-3


def test_short_clip():
    # ~50ms - shorter than win_length=1024 / 22050 ≈ 46ms boundary
    wav = np.random.randn(1100).astype(np.float32)
    mel = MelSpectrogram()(wav)
    assert mel.shape[0] == 80
    assert mel.shape[1] >= 1


def test_dynamic_range_roundtrip():
    x = np.array([0.5, 1.0, 2.0, 5.0, 10.0])
    y = dynamic_range_compression(x)
    z = dynamic_range_decompression(y)
    np.testing.assert_allclose(x, z, rtol=1e-5)


def test_custom_fmax():
    sr = 16000
    extractor = MelSpectrogram(
        sample_rate=sr, n_fft=512, hop_length=128,
        win_length=512, n_mels=64, fmin=50, fmax=7600,
    )
    wav = np.random.randn(sr).astype(np.float32)
    mel = extractor(wav)
    assert mel.shape[0] == 64
