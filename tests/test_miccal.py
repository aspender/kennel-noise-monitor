"""Mic frequency-response compensation tests (synthetic cal file — the
real per-serial file is deliberately not in the repo)."""

import math

import numpy as np

from knm import dsp, miccal

FS = 48000


def write_cal(tmp_path, lines):
    p = tmp_path / "cal.txt"
    # CRLF + tabs, as shipped by Dayton
    p.write_bytes(("\r\n".join(lines) + "\r\n").encode())
    return p


def synth_cal(tmp_path):
    """Mic reads +6 dB hot at 200 Hz, flat at 1 kHz, -4 dB at 8 kHz."""
    rows = ["*1000Hz\t-39.4", "\t"]
    for f in [20, 50, 100, 200, 400, 700, 1000, 2000, 4000, 8000, 16000,
              20000]:
        if f <= 200:
            dev = 6.0 * min(1.0, f / 200)
        elif f < 1000:
            dev = 6.0 * (1000 - f) / 800
        elif f <= 8000:
            dev = -4.0 * (f - 1000) / 7000
        else:
            dev = -4.0
        rows.append(f"{f:.2f}\t{dev:.1f}")
    return write_cal(tmp_path, rows)


def test_parse_cal_file(tmp_path):
    p = synth_cal(tmp_path)
    freqs, devs, sens = miccal.parse_cal_file(p)
    assert sens == -39.4
    assert len(freqs) == 12
    assert freqs[0] == 20 and freqs[-1] == 20000
    assert abs(miccal._dev_at(freqs, devs, [200])[0] - 6.0) < 1e-9


def test_inverse_fir_response(tmp_path):
    freqs, devs, _ = miccal.parse_cal_file(synth_cal(tmp_path))
    h = miccal.design_inverse_fir(freqs, devs, FS)

    def resp_db(f):
        n = np.arange(len(h))
        return 20 * math.log10(abs(np.sum(h * np.exp(-2j * math.pi * f * n / FS))))

    assert abs(resp_db(1000)) < 0.05          # anchored at 1 kHz
    assert abs(resp_db(200) - (-6.0)) < 0.5   # corrects +6 dB hot mic
    assert abs(resp_db(8000) - 4.0) < 0.5     # corrects -4 dB low mic


def test_overlap_add_matches_direct(tmp_path):
    freqs, devs, _ = miccal.parse_cal_file(synth_cal(tmp_path))
    h = miccal.design_inverse_fir(freqs, devs, FS, n_taps=255)
    rng = np.random.default_rng(5)
    x = rng.standard_normal(20000) * 0.1
    direct = np.convolve(x, h)[: len(x)]
    ola = miccal.OverlapAddFIR(h)
    out = []
    pos = 0
    for size in [1234, 4800, 7, 9000, 4959]:
        out.append(ola.process(x[pos:pos + size]))
        pos += size
    out.append(ola.process(x[pos:]))
    y = np.concatenate(out)
    assert np.max(np.abs(y - direct)) < 1e-10


def test_processor_compensation_end_to_end(tmp_path):
    """A 200 Hz tone from a +6 dB-hot mic must come out ~6 dB lower with
    compensation; 1 kHz must be untouched (calibration stays valid)."""
    comp = miccal.MicCompensator(synth_cal(tmp_path), FS)

    def laeq_of(freq, compensated):
        t = np.arange(FS * 3) / FS
        x = 0.05 * np.sin(2 * math.pi * freq * t)
        proc = dsp.MetricsProcessor(
            FS, mic_filter=comp if compensated else None)
        if compensated:
            comp._ola = miccal.OverlapAddFIR(comp.fir)  # reset state
        return proc.process(x)[2].laeq  # settled third second

    assert abs(laeq_of(1000, True) - laeq_of(1000, False)) < 0.05
    diff = laeq_of(200, False) - laeq_of(200, True)
    assert abs(diff - 6.0) < 0.3
