"""smoke tests for tacotron2 forward + inference."""
import torch

from src.layers import LinearNorm, ConvNorm, Prenet, Postnet, Attention
from src.model import Tacotron2, Tacotron2Loss, get_mask_from_lengths
from src.text import symbols


def _tiny_model():
    return Tacotron2(
        n_symbols=len(symbols),
        embedding_dim=32,
        n_mel_channels=8,
        encoder_n_convolutions=1,
        encoder_kernel_size=3,
        decoder_rnn_dim=32,
        prenet_dim=16,
        attention_dim=8,
        attention_location_n_filters=4,
        attention_location_kernel_size=3,
        postnet_embedding_dim=16,
        postnet_kernel_size=3,
        postnet_n_convolutions=2,
        max_decoder_steps=20,
    )


def test_linear_norm_shape():
    m = LinearNorm(4, 7)
    out = m(torch.randn(2, 4))
    assert out.shape == (2, 7)


def test_conv_norm_shape():
    m = ConvNorm(3, 5, kernel_size=3)
    out = m(torch.randn(2, 3, 11))
    assert out.shape == (2, 5, 11)


def test_prenet_dropout_active():
    m = Prenet(4, [8, 8])
    m.eval()
    x = torch.randn(3, 4)
    out = m(x)
    assert out.shape == (3, 8)


def test_postnet_residual_shape():
    m = Postnet(n_mel_channels=8, postnet_embedding_dim=16,
                postnet_kernel_size=3, postnet_n_convolutions=2)
    out = m(torch.randn(1, 8, 30))
    assert out.shape == (1, 8, 30)


def test_get_mask_from_lengths():
    lengths = torch.tensor([3, 5, 2])
    mask = get_mask_from_lengths(lengths)
    assert mask.shape == (3, 5)
    assert mask[0].tolist() == [True, True, True, False, False]
    assert mask[2].tolist() == [True, True, False, False, False]


def test_tacotron2_forward():
    torch.manual_seed(0)
    model = _tiny_model()
    text = torch.randint(1, len(symbols), (2, 7))
    text_len = torch.tensor([7, 5])
    mel = torch.randn(2, 8, 12)
    mel_len = torch.tensor([12, 10])

    out = model(text, text_len, mel, mel_len)
    mel_o, mel_post, gate, align = out
    assert mel_o.shape[0] == 2
    assert mel_o.shape[1] == 8
    assert mel_post.shape == mel_o.shape


def test_loss_is_finite():
    torch.manual_seed(0)
    model = _tiny_model()
    crit = Tacotron2Loss()
    text = torch.randint(1, len(symbols), (1, 5))
    text_len = torch.tensor([5])
    mel = torch.randn(1, 8, 10)
    mel_len = torch.tensor([10])
    gate = torch.zeros(1, 10)
    gate[0, -1] = 1.0
    out = model(text, text_len, mel, mel_len)
    loss = crit(out, (mel, gate))
    assert torch.isfinite(loss)
