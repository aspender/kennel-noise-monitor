"""Audio file writing with FLAC (soundfile) or WAV (stdlib) fallback.

Evidence clips are 16-bit PCM (96 dB dynamic range — ample for this chain).
"""

from __future__ import annotations

import hashlib
import wave
from pathlib import Path

import numpy as np

try:
    import soundfile as sf

    HAVE_SF = True
except ImportError:  # pragma: no cover
    HAVE_SF = False


def preferred_extension() -> str:
    return ".flac" if HAVE_SF else ".wav"


class AudioWriter:
    """Incremental mono audio file writer."""

    def __init__(self, path: str | Path, fs: int):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fs = fs
        self.frames = 0
        if HAVE_SF and self.path.suffix == ".flac":
            self._sf = sf.SoundFile(
                str(self.path), mode="w", samplerate=fs, channels=1,
                subtype="PCM_16", format="FLAC",
            )
            self._wav = None
        else:
            self.path = self.path.with_suffix(".wav")
            self._sf = None
            self._wav = wave.open(str(self.path), "wb")
            self._wav.setnchannels(1)
            self._wav.setsampwidth(2)
            self._wav.setframerate(fs)

    def write(self, block: np.ndarray):
        x = np.clip(np.asarray(block, dtype=np.float64), -1.0, 1.0)
        if self._sf is not None:
            self._sf.write(x)
        else:
            pcm = (x * 32767.0).astype("<i2")
            self._wav.writeframes(pcm.tobytes())
        self.frames += len(x)

    def close(self) -> Path:
        if self._sf is not None:
            self._sf.close()
        else:
            self._wav.close()
        return self.path


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a mono audio file (for clip extraction / tests)."""
    p = Path(path)
    if HAVE_SF:
        data, fs = sf.read(str(p), dtype="float64", always_2d=True)
        return data[:, 0], fs
    with wave.open(str(p), "rb") as w:
        fs = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
        x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32767.0
        if w.getnchannels() > 1:
            x = x[:: w.getnchannels()]
        return x, fs
