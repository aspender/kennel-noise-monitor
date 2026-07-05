"""Calibration workflow.

Procedure (run `knm calibrate`):
1. Fit the calibrator on the EMM-6 (snug seal; O-ring/PTFE if loose).
2. Switch it to 94 dB @ 1 kHz.
3. The app records N seconds, checks the tone is steady, computes the
   unweighted Leq re full scale, and stores offset = 94.0 - measured.
4. Warns if drift from the previous calibration exceeds DRIFT_WARN_DB.

The offset maps dBFS -> dB SPL for the whole chain (mic + cable + Scarlett
at its current, never-to-be-touched gain setting).
"""

from __future__ import annotations

import numpy as np

from . import dsp

DRIFT_WARN_DB = 0.5
STEADINESS_TOLERANCE_DB = 0.3  # max spread of per-second levels


class CalibrationError(RuntimeError):
    pass


def measure_tone(source, seconds: int = 10, discard_first: int = 2):
    """Measure a steady calibration tone. Returns (leq_dbfs, per_second_levels)."""
    fs = source.fs
    per_second = []
    buf = []
    n = 0
    while len(per_second) < seconds:
        block = source.read()
        buf.append(block)
        n += len(block)
        if n >= fs:
            x = np.concatenate(buf)
            per_second.append(dsp.level_dbfs(x[:fs]))
            rest = x[fs:]
            buf = [rest] if len(rest) else []
            n = len(rest)
    levels = np.array(per_second[discard_first:])
    spread = float(levels.max() - levels.min())
    if spread > STEADINESS_TOLERANCE_DB:
        raise CalibrationError(
            f"tone not steady (spread {spread:.2f} dB over "
            f"{len(levels)} s) — check calibrator fit and battery"
        )
    energy = np.mean(10.0 ** (levels / 10.0))
    return 10.0 * float(np.log10(energy)), levels
