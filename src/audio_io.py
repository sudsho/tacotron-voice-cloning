"""WAV writing helper.

Uses soundfile when it is installed. When it is not (offline / no-download
runs) it falls back to the standard-library ``wave`` module writing 16-bit PCM,
so synthesis output and the API can produce a WAV with only numpy + stdlib.
"""
import wave

import numpy as np

try:
    import soundfile as sf
    _HAVE_SF = True
except Exception:
    sf = None
    _HAVE_SF = False


def write_wav(target, audio, sample_rate):
    """Write ``audio`` (float array in [-1, 1]) as a WAV.

    ``target`` may be a path string or a writable binary file-like object.
    """
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if _HAVE_SF:
        if isinstance(target, str):
            sf.write(target, audio, sample_rate)
        else:
            sf.write(target, audio, sample_rate, format="WAV")
        return

    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2")
    # wave.open on a file-like object does not close the underlying object on
    # close(); it only finalizes the header. So calling close() is always safe.
    wf = wave.open(target, "wb")
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(int(sample_rate))
    wf.writeframes(pcm.tobytes())
    wf.close()
