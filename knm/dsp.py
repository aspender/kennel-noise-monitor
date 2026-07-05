"""DSP core: IEC 61672-style frequency weightings, Fast time weighting,
per-second metrics and LAF histogram accumulation.

Design notes
------------
* A- and C-weighting filters are designed from the analogue pole/zero
  definitions in IEC 61672-1 and converted to digital biquad cascades via
  the bilinear transform, normalised to 0 dB at 1 kHz.  At fs = 48 kHz the
  response is within Class 1 tolerances across the audible band except for
  the extreme top of the band (bilinear warping above ~16 kHz), which is
  irrelevant for barking noise.
* Filtering uses scipy.signal.sosfilt when scipy is available (production,
  fast) and falls back to a pure-numpy implementation otherwise (CI/sandbox).
* Levels are computed as dB re full scale: L = 10*log10(mean(x^2)).
  Absolute SPL = level_dbfs + calibration_offset, where the offset is
  established with the 94 dB @ 1 kHz calibrator (see calibration.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

try:  # fast path
    from scipy.signal import sosfilt as _scipy_sosfilt

    HAVE_SCIPY = True
except ImportError:  # pragma: no cover - exercised only without scipy
    HAVE_SCIPY = False

EPS = 1e-30

# ---------------------------------------------------------------------------
# Filter design (numpy-only, so it works with or without scipy)
# ---------------------------------------------------------------------------

# IEC 61672-1 analogue corner frequencies (Hz)
_F1 = 20.598997
_F2 = 107.65265
_F3 = 737.86223
_F4 = 12194.217


def _bilinear_zpk(z, p, k, fs):
    """Bilinear transform of an analogue zpk system (numpy implementation)."""
    z = np.asarray(z, dtype=complex)
    p = np.asarray(p, dtype=complex)
    fs2 = 2.0 * fs
    zd = (fs2 + z) / (fs2 - z)
    pd = (fs2 + p) / (fs2 - p)
    # gain change from the transform
    kd = k * np.real(np.prod(fs2 - z) / np.prod(fs2 - p))
    # analogue zeros at infinity map to z = -1
    zd = np.append(zd, -np.ones(len(p) - len(z)))
    return zd, pd, kd


def _zpk_to_sos_real(z, p, k):
    """Convert zpk with *real* poles/zeros to second-order sections.

    All weighting-filter poles/zeros are real, so pairing is simple:
    sort by magnitude and take them two at a time.
    """
    z = np.sort(np.real(z))[::-1]
    p = np.sort(np.real(p))[::-1]
    assert len(z) == len(p) and len(p) % 2 == 0
    sections = []
    for i in range(0, len(p), 2):
        zz = z[i:i + 2]
        pp = p[i:i + 2]
        b = np.poly(zz)  # [1, -(z1+z2), z1*z2]
        a = np.poly(pp)
        sections.append(np.hstack([b, a]))
    sos = np.array(sections, dtype=float)
    sos[0, :3] *= k
    return sos


def _normalise_at_1khz(sos, fs):
    """Scale a cascade so its magnitude response is exactly 0 dB at 1 kHz."""
    w = 2.0 * math.pi * 1000.0 / fs
    zinv = np.exp(-1j * w)
    h = 1.0 + 0j
    for s in sos:
        h *= (s[0] + s[1] * zinv + s[2] * zinv ** 2) / (
            s[3] + s[4] * zinv + s[5] * zinv ** 2
        )
    sos = sos.copy()
    sos[0, :3] /= abs(h)
    return sos


def a_weighting_sos(fs: float) -> np.ndarray:
    """A-weighting digital filter as second-order sections."""
    z = [0.0, 0.0, 0.0, 0.0]
    p = [
        -2 * math.pi * _F1, -2 * math.pi * _F1,
        -2 * math.pi * _F2, -2 * math.pi * _F3,
        -2 * math.pi * _F4, -2 * math.pi * _F4,
    ]
    zd, pd, kd = _bilinear_zpk(z, p, 1.0, fs)
    sos = _zpk_to_sos_real(zd, pd, kd)
    return _normalise_at_1khz(sos, fs)


def c_weighting_sos(fs: float) -> np.ndarray:
    """C-weighting digital filter as second-order sections."""
    z = [0.0, 0.0]
    p = [
        -2 * math.pi * _F1, -2 * math.pi * _F1,
        -2 * math.pi * _F4, -2 * math.pi * _F4,
    ]
    zd, pd, kd = _bilinear_zpk(z, p, 1.0, fs)
    sos = _zpk_to_sos_real(zd, pd, kd)
    return _normalise_at_1khz(sos, fs)


OCTAVE_CENTRES = [63, 125, 250, 500, 1000, 2000, 4000, 8000]
# bands regarded as bark-dominant for the spectral gate
BARK_BANDS = [250, 500, 1000, 2000]


def butter_bandpass_sos(f_lo: float, f_hi: float, fs: float,
                        order: int = 3) -> np.ndarray:
    """Butterworth band-pass as SOS (analogue prototype -> LP->BP -> bilinear).

    Pure numpy. Order is the prototype order (2*order poles). Response is
    normalised to 0 dB at the geometric centre frequency.
    """
    w1 = 2 * fs * math.tan(math.pi * f_lo / fs)  # pre-warped analogue rad/s
    w2 = 2 * fs * math.tan(math.pi * f_hi / fs)
    w0 = math.sqrt(w1 * w2)
    bw = w2 - w1
    # analogue Butterworth prototype poles (left half plane, unit circle)
    proto = [
        -math.sin(math.pi * (2 * k + 1) / (2 * order))
        + 1j * math.cos(math.pi * (2 * k + 1) / (2 * order))
        for k in range(order)
    ]
    # LP -> BP transform: each prototype pole p yields two poles
    poles = []
    for p in proto:
        pb = p * bw / 2.0
        disc = np.sqrt(pb * pb - w0 * w0 + 0j)
        poles.extend([pb + disc, pb - disc])
    zeros = [0.0] * order  # order zeros at s=0
    zd, pd, kd = _bilinear_zpk(zeros, poles, 1.0, fs)
    # digital: order zeros at z=+1 (from s=0), order at z=-1 (from infinity)
    # pair poles into conjugate biquads, give each a (+1, -1) zero pair
    pd = list(pd)
    pd.sort(key=lambda p: (round(abs(p.imag), 9), p.real))
    used = [False] * len(pd)
    pairs = []
    for i, p in enumerate(pd):
        if used[i]:
            continue
        used[i] = True
        # find conjugate (or nearest remaining, for near-real poles)
        best, best_d = None, None
        for k in range(i + 1, len(pd)):
            if used[k]:
                continue
            d = abs(pd[k] - p.conjugate())
            if best is None or d < best_d:
                best, best_d = k, d
        used[best] = True
        pairs.append((p, pd[best]))
    sections = []
    for p1, p2 in pairs:
        a = np.real(np.poly([p1, p2]))
        b = np.array([1.0, 0.0, -1.0])  # zeros at +1 and -1
        sections.append(np.hstack([b, a]))
    sos = np.array(sections)
    fc = math.sqrt(f_lo * f_hi)
    # normalise at digital centre frequency
    w = 2 * math.pi * fc / fs
    zinv = np.exp(-1j * w)
    h = 1.0 + 0j
    for s in sos:
        h *= (s[0] + s[1] * zinv + s[2] * zinv ** 2) / (
            s[3] + s[4] * zinv + s[5] * zinv ** 2)
    sos[0, :3] /= abs(h)
    return sos


class OctaveBank:
    """Stateful octave-band filter bank; per-block band energies."""

    def __init__(self, fs: int, centres=None):
        self.fs = fs
        self.centres = list(centres or OCTAVE_CENTRES)
        self.filters = []
        for fc in self.centres:
            f1, f2 = fc / math.sqrt(2), fc * math.sqrt(2)
            self.filters.append(SosFilter(butter_bandpass_sos(f1, f2, fs)))

    def energies(self, block: np.ndarray) -> np.ndarray:
        """Sum of squares per band for this block."""
        return np.array(
            [float(np.sum(np.square(f.process(block)))) for f in self.filters]
        )


def bark_band_ratio(band_energies: np.ndarray,
                    centres=None) -> float:
    """Fraction of band energy in the bark-dominant bands (250 Hz-2 kHz)."""
    centres = list(centres or OCTAVE_CENTRES)
    total = float(np.sum(band_energies))
    if total <= 0:
        return 0.0
    idx = [i for i, c in enumerate(centres) if c in BARK_BANDS]
    return float(np.sum(band_energies[idx])) / total


def sos_response_db(sos: np.ndarray, freqs, fs: float) -> np.ndarray:
    """Magnitude response of an SOS cascade in dB at the given frequencies."""
    freqs = np.asarray(freqs, dtype=float)
    out = np.empty(len(freqs))
    for i, f in enumerate(freqs):
        zinv = np.exp(-1j * 2 * math.pi * f / fs)
        h = 1.0 + 0j
        for s in sos:
            h *= (s[0] + s[1] * zinv + s[2] * zinv ** 2) / (
                s[3] + s[4] * zinv + s[5] * zinv ** 2
            )
        out[i] = 20.0 * math.log10(abs(h) + EPS)
    return out


# ---------------------------------------------------------------------------
# Stateful filtering
# ---------------------------------------------------------------------------


def _sosfilt_pure(sos, x, zi):
    """Pure-numpy direct-form-II-transposed SOS filter (slow fallback)."""
    y = np.array(x, dtype=float, copy=True)
    for si, s in enumerate(sos):
        b0, b1, b2, a0, a1, a2 = s
        b1, b2, a1, a2 = b1 / a0, b2 / a0, a1 / a0, a2 / a0
        b0 = b0 / a0
        z1, z2 = zi[si]
        out = np.empty_like(y)
        for n in range(len(y)):
            xn = y[n]
            yn = b0 * xn + z1
            z1 = b1 * xn - a1 * yn + z2
            z2 = b2 * xn - a2 * yn
            out[n] = yn
        zi[si][0], zi[si][1] = z1, z2
        y = out
    return y


class SosFilter:
    """Stateful SOS filter usable across successive blocks."""

    def __init__(self, sos: np.ndarray):
        self.sos = np.asarray(sos, dtype=float)
        self._zi = np.zeros((len(self.sos), 2))

    def process(self, x: np.ndarray) -> np.ndarray:
        if HAVE_SCIPY:
            y, self._zi = _scipy_sosfilt(self.sos, x, zi=self._zi)
            return y
        return _sosfilt_pure(self.sos, x, self._zi)


class ExponentialAverager:
    """Exponential time weighting (tau seconds) applied to squared signal.

    Implements y[n] = y[n-1] + alpha * (x[n] - y[n-1]) which is the discrete
    equivalent of the IEC 61672 RC time weighting.
    """

    def __init__(self, tau: float, fs: float):
        self.alpha = 1.0 - math.exp(-1.0 / (tau * fs))
        self._state = 0.0

    def process(self, x2: np.ndarray) -> np.ndarray:
        if HAVE_SCIPY:
            from scipy.signal import lfilter

            b = [self.alpha]
            a = [1.0, -(1.0 - self.alpha)]
            y, z = lfilter(b, a, x2, zi=[self._state * (1.0 - self.alpha)])
            self._state = y[-1]
            return y
        out = np.empty_like(x2)
        s = self._state
        a = self.alpha
        for n in range(len(x2)):
            s += a * (x2[n] - s)
            out[n] = s
        self._state = s
        return out


# ---------------------------------------------------------------------------
# Per-second metrics
# ---------------------------------------------------------------------------

FAST_TAU = 0.125  # seconds, IEC 61672 'F'
LAF_SAMPLE_HZ = 125  # rate at which LAF is sampled into the histogram

# Histogram spans -140..+140 dB in 0.1 dB bins so both calibrated SPL values
# and uncalibrated dBFS values land in range.
HIST_LO = -140.0
HIST_HI = 140.0
HIST_STEP = 0.1
HIST_N = int(round((HIST_HI - HIST_LO) / HIST_STEP))


def hist_percentile(counts: np.ndarray, pct: float) -> float:
    """Percentile (0-100) from a histogram of LAF samples.

    Note LA90 = level exceeded 90% of the time = 10th percentile.
    """
    total = counts.sum()
    if total == 0:
        return float("nan")
    target = pct / 100.0 * total
    c = np.cumsum(counts)
    # 'right' so that an exact boundary resolves to the higher bin
    idx = int(np.searchsorted(c, target, side="right"))
    idx = min(idx, HIST_N - 1)
    return HIST_LO + (idx + 0.5) * HIST_STEP


@dataclass
class SecondMetrics:
    """Metrics for one second of audio (levels in dB, calibrated)."""

    laeq: float
    lafmax: float
    lafmin: float
    lcpeak: float
    laf_hist: np.ndarray = field(repr=False)
    band_leq: np.ndarray | None = field(default=None, repr=False)
    """Octave-band Leq (dB, calibrated) at OCTAVE_CENTRES, if enabled."""


class MetricsProcessor:
    """Consumes arbitrary-size float32 blocks; emits one SecondMetrics per
    whole second of samples (sample-clock seconds, not wall-clock)."""

    def __init__(self, fs: int, cal_offset_db: float = 0.0,
                 octave_bands: bool = False, mic_filter=None):
        self.fs = fs
        self.cal = cal_offset_db
        self.a_filter = SosFilter(a_weighting_sos(fs))
        self.c_filter = SosFilter(c_weighting_sos(fs))
        self.fast = ExponentialAverager(FAST_TAU, fs)
        self.bank = OctaveBank(fs) if octave_bands else None
        # optional per-unit mic frequency-response compensation
        # (object with .process(block) -> block, e.g. miccal.MicCompensator)
        self.mic_filter = mic_filter
        self._laf_stride = max(1, fs // LAF_SAMPLE_HZ)
        self._laf_phase = 0  # keeps histogram sampling uniform across blocks
        self._reset_second()
        self._carry = np.empty(0, dtype=np.float64)

    def set_cal_offset(self, offset_db: float):
        self.cal = offset_db

    def _reset_second(self):
        self._sumsq = 0.0
        self._n = 0
        self._lafmax_lin = 0.0
        self._lafmin_lin = float("inf")
        self._cpeak = 0.0
        self._hist = np.zeros(HIST_N, dtype=np.int64)
        self._band_sumsq = (
            np.zeros(len(OCTAVE_CENTRES)) if self.bank else None
        )

    def _finish_second(self) -> SecondMetrics:
        laeq = 10.0 * math.log10(self._sumsq / self._n + EPS) + self.cal
        lafmax = 10.0 * math.log10(self._lafmax_lin + EPS) + self.cal
        lafmin = 10.0 * math.log10(self._lafmin_lin + EPS) + self.cal
        lcpeak = 20.0 * math.log10(self._cpeak + EPS) + self.cal
        band_leq = None
        if self._band_sumsq is not None:
            band_leq = (
                10.0 * np.log10(self._band_sumsq / self._n + EPS) + self.cal
            )
        m = SecondMetrics(laeq, lafmax, lafmin, lcpeak, self._hist, band_leq)
        self._reset_second()
        return m

    def process(self, block: np.ndarray) -> list[SecondMetrics]:
        """Feed a block of mono float samples; returns completed seconds."""
        block = np.asarray(block, dtype=np.float64)
        if self.mic_filter is not None:
            block = self.mic_filter.process(block)
        x = np.concatenate([self._carry, block])
        out: list[SecondMetrics] = []
        pos = 0
        while len(x) - pos + self._n >= self.fs:
            take = self.fs - self._n
            out.append(self._process_exact(x[pos:pos + take], finish=True))
            pos += take
        if pos < len(x):
            self._process_exact(x[pos:], finish=False)
        self._carry = np.empty(0, dtype=np.float64)
        return out

    def _process_exact(self, x: np.ndarray, finish: bool):
        xa = self.a_filter.process(x)
        xc = self.c_filter.process(x)
        laf_lin = self.fast.process(xa * xa)

        self._sumsq += float(np.sum(xa * xa))
        self._n += len(x)
        self._cpeak = max(self._cpeak, float(np.max(np.abs(xc))))
        if self.bank is not None:
            self._band_sumsq += self.bank.energies(x)

        # LAFmax/min at full resolution (segmentation-invariant)
        self._lafmax_lin = max(self._lafmax_lin, float(np.max(laf_lin)))
        self._lafmin_lin = min(self._lafmin_lin, float(np.min(laf_lin)))

        # histogram from strided LAF samples, phase carried across blocks
        start = (self._laf_stride - self._laf_phase) % self._laf_stride
        samples = laf_lin[start:: self._laf_stride]
        self._laf_phase = (self._laf_phase + len(x)) % self._laf_stride
        if len(samples):
            laf_db = 10.0 * np.log10(samples + EPS) + self.cal
            idx = np.clip(
                ((laf_db - HIST_LO) / HIST_STEP).astype(np.int64),
                0, HIST_N - 1,
            )
            np.add.at(self._hist, idx, 1)

        if finish:
            return self._finish_second()
        return None


def level_dbfs(x: np.ndarray) -> float:
    """Unweighted mean-square level of a block, dB re full scale."""
    x = np.asarray(x, dtype=np.float64)
    return 10.0 * math.log10(float(np.mean(x * x)) + EPS)
