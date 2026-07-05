"""Aggregation, storage, calibration workflow and end-to-end tests."""

import math
import time

import numpy as np
import pytest

from knm import aggregate, calibration, capture, dsp
from knm.engine import Engine
from knm.storage import Store


def make_second(laeq=40.0, lafmax=55.0, laf_level=38.0):
    hist = np.zeros(dsp.HIST_N, dtype=np.int64)
    idx = int(round((laf_level - dsp.HIST_LO) / dsp.HIST_STEP))
    hist[idx] = dsp.LAF_SAMPLE_HZ
    return dsp.SecondMetrics(laeq, lafmax, 30.0, 70.0, hist)


def test_interval_alignment():
    # 12:07:30 UTC in winter (GMT) -> interval starts 12:00:00
    ts = 1736942850.0  # 2025-01-15 12:07:30 UTC
    st = aggregate.interval_start(ts)
    assert time.strftime("%H:%M:%S", time.gmtime(st)) == "12:00:00"


def test_accumulator_emits_on_boundary(tmp_path):
    acc = aggregate.IntervalAccumulator(session_id=1, cal_offset_db=120.0)
    base = aggregate.interval_start(time.time())
    finished = []
    for i in range(1800):  # two full intervals
        row = acc.add_second(base + i, make_second())
        if row:
            finished.append(row)
    assert len(finished) == 1  # first interval closed when second begins
    row = finished[0]
    assert row["n_seconds"] == 900
    assert row["complete"] == 1
    assert abs(row["laeq"] - 40.0) < 0.01
    assert abs(row["la90"] - 38.0) < 0.11
    tail = acc.flush()
    assert tail["n_seconds"] == 900


def test_incomplete_interval_flag():
    acc = aggregate.IntervalAccumulator(session_id=1)
    base = aggregate.interval_start(time.time())
    for i in range(100):
        acc.add_second(base + i, make_second())
    row = acc.flush()
    assert row["complete"] == 0
    assert row["n_seconds"] == 100


def test_store_roundtrip(tmp_path):
    store = Store(tmp_path / "t.sqlite")
    sid = store.start_session("garden", mic_height_m=1.4)
    off, drift = store.add_calibration(94.0, -30.0, sid, kind="initial")
    assert off == 124.0 and drift is None
    off2, drift2 = store.add_calibration(94.0, -30.2, sid)
    assert abs(drift2 - 0.2) < 1e-9
    store.write_second(1000.0, sid, make_second())
    store.write_interval({
        "ts_utc": 900.0, "session_id": sid, "laeq": 41.0, "lafmax": 60.0,
        "la90": 35.0, "la50": 38.0, "la10": 45.0, "n_seconds": 900,
        "complete": 1, "cal_offset_db": off2,
    })
    store.commit()
    assert store.db.execute("SELECT COUNT(*) FROM seconds").fetchone()[0] == 1
    assert store.active_session()[0] == sid
    store.end_session(sid)
    assert store.active_session() is None
    store.close()


def test_calibration_measure_tone_steady():
    fs = 48000
    amp = 0.05

    class ToneSource:
        def __init__(self):
            self.fs = fs
            self._t = 0

        def read(self, timeout=5.0):
            n = 4800
            t = (np.arange(n) + self._t) / fs
            self._t += n
            return amp * np.sin(2 * math.pi * 1000 * t)

    level, per_sec = calibration.measure_tone(ToneSource(), seconds=5)
    assert abs(level - 10 * math.log10(amp * amp / 2)) < 0.05


def test_calibration_rejects_unsteady_tone():
    fs = 48000

    class BadSource:
        def __init__(self):
            self.fs = fs
            self._i = 0

        def read(self, timeout=5.0):
            self._i += 1
            amp = 0.05 * (1 + 0.2 * (self._i % 7))
            return amp * np.random.default_rng(self._i).standard_normal(4800)

    with pytest.raises(calibration.CalibrationError):
        calibration.measure_tone(BadSource(), seconds=5)


def test_end_to_end_synthetic(tmp_path):
    """Full pipeline: synthetic source -> engine -> SQLite."""
    store = Store(tmp_path / "e2e.sqlite")
    sid = store.start_session("test-position")

    def factory():
        return capture.SyntheticSource(
            fs=48000, blocksize=4800, duration_s=8, seed=3,
            bark_rate_per_min=30.0,
        )

    eng = Engine(store, factory, 48000, sid, cal_offset_db=120.0,
                 cfg={"bands": {"enabled": False},
                      "weather": {"enabled": False}})
    eng.run()

    n_sec = store.db.execute("SELECT COUNT(*) FROM seconds").fetchone()[0]
    assert n_sec == 8
    rows = store.db.execute(
        "SELECT laeq, lafmax FROM seconds ORDER BY ts_utc").fetchall()
    laeqs = [r[0] for r in rows]
    lafmaxes = [r[1] for r in rows]
    # calibrated synthetic background lands in a plausible rural range
    assert 20 < min(laeqs) < 70
    # bark seconds push LAFmax well above the quietest seconds
    assert max(lafmaxes) > min(laeqs) + 10
    # partial interval flushed on stop
    n_int = store.db.execute("SELECT COUNT(*) FROM intervals").fetchone()[0]
    assert n_int == 1
    store.close()


def test_rebuild_intervals(tmp_path):
    store = Store(tmp_path / "r.sqlite")
    sid = store.start_session("p")
    base = aggregate.interval_start(time.time()) - 3600  # an hour ago
    for i in range(900):
        store.write_second(base + i, sid, make_second(laeq=42.0, lafmax=58.0))
    store.commit()
    n = aggregate.rebuild_intervals(store)
    assert n == 1
    row = store.db.execute(
        "SELECT laeq, lafmax, complete, rebuilt FROM intervals").fetchone()
    assert abs(row[0] - 42.0) < 0.01
    assert row[1] == 58.0
    assert row[2] == 1 and row[3] == 1
    store.close()
