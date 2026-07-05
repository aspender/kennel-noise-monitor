"""Audio sources: real device (sounddevice/CoreAudio), file playback, and a
synthetic kennel simulator for end-to-end testing without hardware.

All sources yield float64 mono blocks via `read()` and expose `fs`.
"""

from __future__ import annotations

import math
import queue
import time

import numpy as np

try:
    import sounddevice as sd

    HAVE_SD = True
except (ImportError, OSError):  # OSError: PortAudio missing
    HAVE_SD = False


class SourceError(RuntimeError):
    pass


class DeviceSource:
    """Capture from a CoreAudio input device via sounddevice.

    Blocks arrive on a callback thread and are handed over through a queue;
    `read()` raises SourceError on overflow/device loss so the engine can
    log a gap and restart.
    """

    def __init__(self, fs: int = 48000, device: str | int | None = None,
                 blocksize: int = 4800, channel: int = 0):
        if not HAVE_SD:
            raise SourceError("sounddevice/PortAudio not available")
        self.fs = fs
        self.channel = channel
        self._q: queue.Queue = queue.Queue(maxsize=256)
        self._status_error = None
        self._stream = sd.InputStream(
            samplerate=fs, device=device, channels=channel + 1,
            dtype="float32", blocksize=blocksize, callback=self._callback,
        )

    def _callback(self, indata, frames, time_info, status):
        if status and (status.input_overflow or status.input_underflow):
            self._status_error = str(status)
        try:
            self._q.put_nowait(indata[:, self.channel].astype(np.float64))
        except queue.Full:
            self._status_error = "queue overflow (processing too slow)"

    def __enter__(self):
        self._stream.start()
        return self

    def __exit__(self, *exc):
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass

    def read(self, timeout: float = 5.0) -> np.ndarray:
        if self._status_error:
            err, self._status_error = self._status_error, None
            raise SourceError(err)
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            raise SourceError("no audio from device (disconnected?)")


class FileSource:
    """Read from an audio file (for reprocessing or tests). Real-time pacing
    optional."""

    def __init__(self, path: str, blocksize: int = 4800, realtime: bool = False):
        import soundfile as sf

        self._f = sf.SoundFile(path)
        self.fs = self._f.samplerate
        self.blocksize = blocksize
        self.realtime = realtime

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._f.close()

    def read(self, timeout: float = 5.0) -> np.ndarray:
        data = self._f.read(self.blocksize, dtype="float64", always_2d=True)
        if len(data) == 0:
            raise EOFError
        if self.realtime:
            time.sleep(len(data) / self.fs)
        return data[:, 0]


class SyntheticSource:
    """Synthetic rural soundscape + intermittent 'barking' for pipeline tests.

    Background: low-level pink-ish noise (~35 dB below FS).
    Barks: bursts of 300-900 Hz energy with fast attack, ~250 ms, grouped
    into bouts. Deterministic with seed.
    """

    def __init__(self, fs: int = 48000, blocksize: int = 4800,
                 duration_s: float | None = None, seed: int = 1,
                 realtime: bool = False, bark_rate_per_min: float = 4.0,
                 background_dbfs: float = -55.0, bark_dbfs: float = -18.0):
        self.fs = fs
        self.blocksize = blocksize
        self.duration_s = duration_s
        self.realtime = realtime
        self._rng = np.random.default_rng(seed)
        self._samples_out = 0
        self._bark_env = self._make_bark_envelope()
        self._pending_bark = np.empty(0)
        self._p_bark_per_block = bark_rate_per_min / 60.0 * (blocksize / fs)
        self._bg_amp = 10 ** (background_dbfs / 20.0)
        self._bark_amp = 10 ** (bark_dbfs / 20.0)
        # single-pole lowpass state to make background 'pink-ish'
        self._lp = 0.0

    def _make_bark_envelope(self) -> np.ndarray:
        n = int(0.25 * self.fs)
        t = np.arange(n) / self.fs
        return np.exp(-t / 0.06) * (1 - np.exp(-t / 0.004))

    def _make_bark(self) -> np.ndarray:
        f0 = self._rng.uniform(300, 900)
        n = len(self._bark_env)
        t = np.arange(n) / self.fs
        tone = (
            np.sin(2 * math.pi * f0 * t)
            + 0.5 * np.sin(2 * math.pi * 2 * f0 * t)
            + 0.25 * np.sin(2 * math.pi * 3 * f0 * t)
        )
        noise = self._rng.standard_normal(n) * 0.3
        return self._bark_amp * self._bark_env * (tone + noise)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def read(self, timeout: float = 5.0) -> np.ndarray:
        if (
            self.duration_s is not None
            and self._samples_out >= self.duration_s * self.fs
        ):
            raise EOFError
        white = self._rng.standard_normal(self.blocksize)
        out = np.empty(self.blocksize)
        lp = self._lp
        for i in range(self.blocksize):  # cheap 1-pole pinkening
            lp += 0.02 * (white[i] - lp)
            out[i] = lp
        self._lp = lp
        block = out * self._bg_amp * 12.0

        if len(self._pending_bark):
            n = min(len(self._pending_bark), self.blocksize)
            block[:n] += self._pending_bark[:n]
            self._pending_bark = self._pending_bark[n:]
        elif self._rng.random() < self._p_bark_per_block:
            nb = self._rng.integers(1, 6)  # bout of 1-5 barks
            gap = int(0.15 * self.fs)
            bout = []
            for _ in range(nb):
                bout.append(self._make_bark())
                bout.append(np.zeros(gap))
            self._pending_bark = np.concatenate(bout)

        self._samples_out += self.blocksize
        if self.realtime:
            time.sleep(self.blocksize / self.fs)
        return block


def list_devices() -> str:
    if not HAVE_SD:
        return "sounddevice not available on this system"
    return str(sd.query_devices())
