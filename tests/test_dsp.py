"""DSP verification tests.

These check the maths that any challenge to the evidence would probe:
weighting-filter accuracy against IEC 61672 nominal values, level
computation, Fast weighting behaviour, and percentile statistics.
"""

import math

import numpy as np
import pytest

from knm import dsp

FS = 48000

# IEC 61672-1 nominal A-weighting values (dB) at standard frequencies
A_NOMINAL = {
    63: -26.2, 125: -16.1, 250: -8.6, 500: -3.2,
    1000: 0.0, 2000: 1.2, 4000: 1.0, 8000: -1.1,
}
# Class 1 tolerance is roughly +/-0.7 dB in the mid band, wider at extremes;
# allow 0.5 dB here (design accuracy, not device accuracy) except 8 kHz
# where bilinear warping costs a little more.
A_TOL = {63: 0.5, 125: 0.5, 250: 0.5, 500: 0.5,
         1000: 0.01, 2000: 0.5, 4000: 0.5, 8000: 1.0}

C_NOMINAL = {63: -0.8, 125: -0.2, 1000: 0.0, 4000: -0.8, 8000: -3.0}


def test_a_weighting_response():
    sos = dsp.a_weighting_sos(FS)
    freqs = list(A_NOMINAL)
    resp = dsp.sos_response_db(sos, freqs, FS)
    for f, r in zip(freqs, resp):
        assert abs(r - A_NOMINAL[f]) < A_TOL[f], f"A-weight at {f} Hz: {r:.2f}"


def test_c_weighting_response():
    sos = dsp.c_weighting_sos(FS)
    freqs = list(C_NOMINAL)
    resp = dsp.sos_response_db(sos, freqs, FS)
    for f, r in zip(freqs, resp):
        assert abs(r - C_NOMINAL[f]) < 1.0, f"C-weight at {f} Hz: {r:.2f}"


def _sine(freq, seconds, amp=0.1):
    t = np.arange(int(FS * seconds)) / FS
    return amp * np.sin(2 * math.pi * freq * t)


def test_laeq_of_1khz_sine_matches_rms():
    """A 1 kHz sine: LAeq must equal unweighted level (A=0 dB at 1 kHz)."""
    amp = 0.05
    x = _sine(1000, 3, amp)
    proc = dsp.MetricsProcessor(FS, cal_offset_db=0.0)
    seconds = proc.process(x)
    expected = 10 * math.log10(amp * amp / 2)  # mean square of sine
    # skip first second (filter settling)
    for m in seconds[1:]:
        assert abs(m.laeq - expected) < 0.05


def test_calibration_offset_applied():
    amp = 0.05
    x = _sine(1000, 3, amp)
    dbfs = 10 * math.log10(amp * amp / 2)
    offset = 94.0 - dbfs
    proc = dsp.MetricsProcessor(FS, cal_offset_db=offset)
    seconds = proc.process(x)
    for m in seconds[1:]:
        assert abs(m.laeq - 94.0) < 0.05


def test_500hz_sine_has_a_weighting_attenuation():
    amp = 0.05
    x = _sine(500, 3, amp)
    proc = dsp.MetricsProcessor(FS)
    seconds = proc.process(x)
    unweighted = 10 * math.log10(amp * amp / 2)
    for m in seconds[1:]:
        assert abs((m.laeq - unweighted) - (-3.2)) < 0.3


def test_lafmax_captures_burst():
    """A short loud burst must raise LAFmax well above LAeq."""
    x = _sine(1000, 3, 0.005)
    burst = _sine(1000, 0.2, 0.5)
    x[FS:FS + len(burst)] += burst
    proc = dsp.MetricsProcessor(FS)
    seconds = proc.process(x)
    laeqs = [m.laeq for m in seconds]
    lafmaxes = [m.lafmax for m in seconds]
    assert max(lafmaxes) > max(laeqs) + 6
    # burst is in second 1
    assert lafmaxes[1] == max(lafmaxes)


def test_fast_weighting_rise_time():
    """Tone step: LAF should reach within ~1 dB of final level in ~0.5 s
    (tau=125 ms => 4 tau) and not instantaneously."""
    x = np.concatenate([np.zeros(FS), _sine(1000, 2, 0.1)])
    proc = dsp.MetricsProcessor(FS)
    fast = dsp.ExponentialAverager(dsp.FAST_TAU, FS)
    a = dsp.SosFilter(dsp.a_weighting_sos(FS))
    xa = a.process(x)
    laf = fast.process(xa * xa)
    final = laf[-1]
    # 125 ms after step: should be ~63% of final energy (1 tau)
    at_1tau = laf[FS + int(0.125 * FS)]
    assert 0.5 < at_1tau / final < 0.75
    # 1 s after step: within 0.1 dB
    at_1s = laf[FS + FS]
    assert abs(10 * math.log10(at_1s / final)) < 0.1


def test_hist_percentiles():
    counts = np.zeros(dsp.HIST_N, dtype=np.int64)

    def bin_of(db):
        return int(round((db - dsp.HIST_LO) / dsp.HIST_STEP))

    # 90 samples at 30 dB, 10 samples at 60 dB
    counts[bin_of(30.0)] = 90
    counts[bin_of(60.0)] = 10
    la90 = dsp.hist_percentile(counts, 10.0)  # exceeded 90% of time
    la10 = dsp.hist_percentile(counts, 90.0)
    assert abs(la90 - 30.0) < 0.11
    assert abs(la10 - 60.0) < 0.11


def test_processor_handles_odd_block_sizes():
    """Metrics must be identical regardless of block segmentation."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal(FS * 2) * 0.01
    p1 = dsp.MetricsProcessor(FS)
    r1 = p1.process(x)
    p2 = dsp.MetricsProcessor(FS)
    r2 = []
    pos = 0
    for size in [1234, 48000, 7, 20000, 47999]:
        r2.extend(p2.process(x[pos:pos + size]))
        pos += size
    r2.extend(p2.process(x[pos:]))
    assert len(r1) == len(r2) == 2
    for a, b in zip(r1, r2):
        assert abs(a.laeq - b.laeq) < 1e-9
        assert abs(a.lafmax - b.lafmax) < 1e-9
