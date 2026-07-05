"""Per-unit microphone frequency-response compensation.

Loads a Dayton/Cross-Spectrum style calibration file (as supplied with the
EMM-6):

    *1000Hz<TAB>-39.4          <- sensitivity at 1 kHz, dBV/Pa
    20.00<TAB>0.6              <- frequency (Hz), deviation from flat (dB)
    ...

and builds a linear-phase FIR that applies the *inverse* of the measured
deviation, normalised to exactly 0 dB at 1 kHz. Anchoring at 1 kHz means
the acoustic-calibrator offset (94 dB @ 1 kHz) remains valid unchanged.

The filter runs streaming via overlap-add; output blocks match input
blocks sample-for-sample (the linear-phase group delay of ~n_taps/2
samples, ~21 ms, is irrelevant for 1-second metrics).
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np

log = logging.getLogger("knm.miccal")

DEFAULT_TAPS = 2047


def parse_cal_file(path: str | Path):
    """Returns (freqs_hz, deviation_db, sensitivity_dbv_pa_or_None)."""
    freqs, devs, sens = [], [], None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip().replace(",", "\t")
            if not line:
                continue
            if line.startswith("*"):
                # e.g. "*1000Hz\t-39.4"
                parts = line[1:].split()
                try:
                    sens = float(parts[-1])
                except (ValueError, IndexError):
                    pass
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                freqs.append(float(parts[0]))
                devs.append(float(parts[1]))
            except ValueError:
                continue
    if len(freqs) < 8:
        raise ValueError(f"calibration file {path}: too few points")
    order = np.argsort(freqs)
    return np.asarray(freqs)[order], np.asarray(devs)[order], sens


def _dev_at(freqs: np.ndarray, devs: np.ndarray, f) -> np.ndarray:
    """Deviation (dB) interpolated in log-frequency, flat beyond the ends."""
    f = np.maximum(np.asarray(f, dtype=float), 1e-3)
    return np.interp(np.log(f), np.log(freqs), devs,
                     left=devs[0], right=devs[-1])


def design_inverse_fir(freqs: np.ndarray, devs: np.ndarray, fs: int,
                       n_taps: int = DEFAULT_TAPS) -> np.ndarray:
    """Linear-phase FIR with response = -deviation, 0 dB at 1 kHz."""
    n_fft = 1
    while n_fft < 8 * n_taps:
        n_fft *= 2
    grid = np.fft.rfftfreq(n_fft, 1.0 / fs)
    dev = _dev_at(freqs, devs, grid)
    dev_1k = float(_dev_at(freqs, devs, [1000.0])[0])
    mag = 10.0 ** (-(dev - dev_1k) / 20.0)   # inverse, anchored at 1 kHz
    # zero-phase impulse response, then shift to causal linear phase
    ir = np.fft.irfft(mag, n_fft)
    ir = np.roll(ir, n_taps // 2)[:n_taps]
    ir *= np.hanning(n_taps)
    # re-anchor exactly at 1 kHz after windowing
    w = 2 * math.pi * 1000.0 / fs
    h1k = abs(np.sum(ir * np.exp(-1j * w * np.arange(n_taps))))
    return ir / h1k


class OverlapAddFIR:
    """Streaming FIR by overlap-add; per-call output length == input."""

    def __init__(self, h: np.ndarray):
        self.h = np.asarray(h, dtype=np.float64)
        m = len(self.h)
        self.n_fft = 1
        while self.n_fft < 4 * m:
            self.n_fft *= 2
        self.block = self.n_fft - m + 1
        self.H = np.fft.rfft(self.h, self.n_fft)
        self._tail = np.zeros(m - 1)

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        out = np.empty_like(x)
        pos = 0
        while pos < len(x):
            seg = x[pos:pos + self.block]
            y = np.fft.irfft(np.fft.rfft(seg, self.n_fft) * self.H,
                             self.n_fft)[:len(seg) + len(self.h) - 1]
            y[:len(self._tail)] += self._tail
            out[pos:pos + len(seg)] = y[:len(seg)]
            self._tail = y[len(seg):].copy()
            pos += len(seg)
        return out


class MicCompensator:
    """Loads a cal file and exposes a streaming compensation filter."""

    def __init__(self, path: str | Path, fs: int,
                 n_taps: int = DEFAULT_TAPS):
        self.path = str(path)
        self.freqs, self.devs, self.sensitivity_dbv_pa = parse_cal_file(path)
        self.fir = design_inverse_fir(self.freqs, self.devs, fs, n_taps)
        self._ola = OverlapAddFIR(self.fir)
        log.info(
            "mic cal loaded: %s (%d points, %.1f..%.0f Hz, sens %s dBV/Pa)",
            Path(path).name, len(self.freqs), self.freqs[0], self.freqs[-1],
            self.sensitivity_dbv_pa,
        )

    def process(self, block: np.ndarray) -> np.ndarray:
        return self._ola.process(block)

    def deviation_at(self, f) -> np.ndarray:
        return _dev_at(self.freqs, self.devs, f)
