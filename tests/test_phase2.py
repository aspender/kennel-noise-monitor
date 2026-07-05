"""Phase 2 tests: event detection, clips, ring buffer, weather, diary."""

import json
import time
from pathlib import Path

import numpy as np
import pytest

from knm import audioio, capture, weather
from knm.engine import Engine
from knm.events import ClipCapture, EventDetector
from knm.ring import RingWriter
from knm.storage import Store

FS = 48000


# -- event detector ----------------------------------------------------------

def feed_quiet(det, ts, n, laeq=30.0):
    for i in range(n):
        assert det.add_second(ts + i, laeq, laeq + 2) is None
    return ts + n


def test_detector_basic_event():
    det = EventDetector({"bg_warmup_s": 30, "abs_min_lafmax_db": 40.0})
    ts = feed_quiet(det, 1000.0, 60)
    # 3 loud seconds
    for i in range(3):
        assert det.add_second(ts + i, 55.0, 62.0) is None
    # quiet again; event closes after merge_gap_s+1 quiet seconds
    ev = None
    i = 3
    while ev is None and i < 10:
        ev = det.add_second(ts + i, 30.0, 32.0)
        i += 1
    assert ev is not None
    assert ev.n_seconds == 3
    assert abs(ev.lafmax - 62.0) < 1e-9
    assert abs(ev.start_ts - ts) < 1e-9
    assert abs(ev.background_db - 30.0) < 0.5


def test_detector_merges_close_events():
    det = EventDetector({"bg_warmup_s": 30, "merge_gap_s": 2})
    ts = feed_quiet(det, 0.0, 60)
    det.add_second(ts, 55.0, 62.0)
    det.add_second(ts + 1, 30.0, 32.0)      # 1 quiet s (within merge gap)
    det.add_second(ts + 2, 55.0, 60.0)
    ev = None
    i = 3
    while ev is None:
        ev = det.add_second(ts + i, 30.0, 32.0)
        i += 1
    assert ev.n_seconds == 2
    assert ev.end_ts - ev.start_ts == 3.0    # spans the gap


def test_detector_absolute_floor():
    """Quiet-night fluctuations below the absolute floor don't trigger."""
    det = EventDetector({"bg_warmup_s": 30, "abs_min_lafmax_db": 40.0})
    ts = feed_quiet(det, 0.0, 60, laeq=15.0)
    for i in range(5):
        assert det.add_second(ts + i, 30.0, 35.0) is None  # +20 dB but < 40
    assert det._current is None


def test_detector_ignores_barking_in_background():
    """Triggered seconds must not feed the background tracker."""
    det = EventDetector({"bg_warmup_s": 30})
    ts = feed_quiet(det, 0.0, 120, laeq=30.0)
    for i in range(120):  # long barking spell
        det.add_second(ts + i, 55.0, 62.0)
    assert det.bg.level < 32.0


# -- clip capture ------------------------------------------------------------

def test_clip_capture_writes_preroll_and_hash(tmp_path):
    cc = ClipCapture(FS, {"clips_dir": str(tmp_path), "pre_roll_s": 1.0,
                          "post_roll_s": 0.5, "max_clip_s": 10.0})
    rng = np.random.default_rng(1)
    ts = 1000.0
    blocksize = 4800
    # 2 s of pre-event audio
    for i in range(20):
        cc.add_block(ts + i * 0.1, rng.standard_normal(blocksize) * 0.01)
    cc.start_clip(event_start_ts=ts + 2.0)
    assert cc.recording
    # 1 s of event audio then close
    for i in range(10):
        cc.add_block(ts + 2.0 + i * 0.1, rng.standard_normal(blocksize) * 0.1)
    cc.schedule_close(ts + 3.0)
    for i in range(10):
        t = ts + 3.0 + i * 0.1
        cc.add_block(t, rng.standard_normal(blocksize) * 0.01)
        if cc.clip_should_close(t):
            break
    path, start, digest = cc.finish_clip()
    assert path.exists()
    assert start <= ts + 1.05  # includes ~1 s pre-roll
    x, fs = audioio.read_audio(path)
    assert len(x) > FS  # more than a second of audio
    assert digest == audioio.sha256_file(path)


# -- ring buffer -------------------------------------------------------------

def test_ring_segments_and_extract(tmp_path):
    r = RingWriter(1000, {"dir": str(tmp_path), "segment_s": 2,
                          "retention_hours": 48})
    t0 = time.time() - 10
    # 6 s of audio with a marker in seconds 3-4
    for i in range(6):
        amp = 0.5 if 3 <= i < 4 else 0.01
        r.add_block(t0 + i, np.full(1000, amp))
    r.close()
    assert len(r.segments()) == 3
    res = r.extract(t0 + 3, t0 + 4, tmp_path / "out.wav")
    assert res is not None
    path, digest = res
    x, fs = audioio.read_audio(path)
    assert abs(len(x) - 1000) <= 1
    assert np.mean(np.abs(x)) > 0.4  # got the loud second


def test_ring_prune(tmp_path):
    r = RingWriter(1000, {"dir": str(tmp_path), "segment_s": 2,
                          "retention_hours": 1})
    old = time.time() - 7200
    for i, ts in enumerate([old, time.time() - 10]):
        w = audioio.AudioWriter(tmp_path / f"ring_{int(ts * 1000)}.wav", 1000)
        w.write(np.zeros(100))
        w.close()
    r.prune()
    remaining = list(tmp_path.glob("ring_*"))
    assert len(remaining) == 1
    assert str(int(old * 1000)) not in remaining[0].name


# -- weather -----------------------------------------------------------------

def test_weather_parse_and_exclusion():
    payload = {"current": {"temperature_2m": 14.2, "precipitation": 0.0,
                           "wind_speed_10m": 3.1, "wind_direction_10m": 200}}
    row = weather.parse_current(payload)
    assert row["wind_ms"] == 3.1
    cfg = weather.DEFAULTS
    assert weather.excluded(row, cfg) == 0
    row["wind_ms"] = 6.0
    assert weather.excluded(row, cfg) == 1
    row["wind_ms"] = 2.0
    row["precip_mm"] = 0.4
    assert weather.excluded(row, cfg) == 1


def test_weather_poller_thread_safety(tmp_path):
    """Regression: poller must not reuse the main thread's SQLite
    connection — it writes from its own thread via its own connection."""
    store = Store(tmp_path / "wt.sqlite")
    calls = {"n": 0}

    def fake_fetch(cfg):
        calls["n"] += 1
        return {"ts_utc": time.time() + calls["n"], "temperature_c": 9.0,
                "wind_ms": 1.0, "wind_dir_deg": 10, "precip_mm": 0.0}

    orig = weather.fetch_current
    weather.fetch_current = fake_fetch
    try:
        p = weather.WeatherPoller(store, {"poll_s": 3600})
        p.start()
        deadline = time.time() + 10
        while time.time() < deadline:
            n = store.db.execute(
                "SELECT COUNT(*) FROM weather").fetchone()[0]
            if n >= 1:
                break
            time.sleep(0.1)
        p.stop()
        p.join(timeout=10)
        assert n >= 1, "poller thread wrote no weather rows"
        assert calls["n"] >= 1
    finally:
        weather.fetch_current = orig
        store.close()


def test_weather_storage(tmp_path):
    store = Store(tmp_path / "w.sqlite")
    store.write_weather({"ts_utc": 123.0, "temperature_c": 10.0,
                         "wind_ms": 2.0, "wind_dir_deg": 90,
                         "precip_mm": 0.0, "excluded": 0})
    assert store.db.execute("SELECT COUNT(*) FROM weather").fetchone()[0] == 1
    store.close()


# -- diary -------------------------------------------------------------------

def test_diary(tmp_path):
    store = Store(tmp_path / "d.sqlite")
    did = store.add_diary("continuous barking, ~6 dogs in paddock")
    row = store.db.execute(
        "SELECT text FROM diary WHERE id=?", (did,)).fetchone()
    assert "6 dogs" in row[0]
    store.close()


# -- redaction ---------------------------------------------------------------

def test_redact_event(tmp_path):
    store = Store(tmp_path / "r.sqlite")
    sid = store.start_session("p")

    class Ev:
        start_ts, end_ts, n_seconds = 100.0, 103.0, 3
        lafmax, laeq, background_db = 60.0, 55.0, 30.0

    eid = store.write_event(sid, Ev)
    clip = tmp_path / "c.wav"
    w = audioio.AudioWriter(clip, 1000)
    w.write(np.zeros(100))
    w.close()
    store.attach_clip([eid], str(clip), 99.0, "abc")
    path = store.redact_event(eid)
    assert path == str(clip)
    row = store.db.execute(
        "SELECT redacted, clip_path FROM events WHERE id=?", (eid,)
    ).fetchone()
    assert row[0] == 1 and row[1] is None
    store.close()


# -- end to end --------------------------------------------------------------

def test_end_to_end_phase2(tmp_path):
    """Synthetic barking must produce events with hashed audio clips."""
    store = Store(tmp_path / "e2e.sqlite")
    sid = store.start_session("test")

    def factory():
        return capture.SyntheticSource(
            fs=FS, blocksize=4800, duration_s=120, seed=11,
            bark_rate_per_min=20.0, bark_dbfs=-15.0,
        )

    cfg = {
        "events": {"bg_warmup_s": 20, "bg_window_s": 120,
                   "onset_delta_db": 8.0, "abs_min_lafmax_db": 50.0,
                   "pre_roll_s": 2.0, "post_roll_s": 2.0,
                   "clips_dir": str(tmp_path / "clips")},
        "ring": {"enabled": True, "dir": str(tmp_path / "ring"),
                 "segment_s": 30},
        "weather": {"enabled": False},
        "bands": {"enabled": False},  # pure-python fallback too slow in CI
    }
    eng = Engine(store, factory, FS, sid, cal_offset_db=120.0, cfg=cfg)
    eng.run()

    n_ev = store.db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    assert n_ev >= 1, "no events detected in synthetic barking"
    rows = store.db.execute(
        "SELECT clip_path, clip_sha256, lafmax, background_db FROM events"
    ).fetchall()
    with_clips = [r for r in rows if r[0]]
    assert with_clips, "no clips attached"
    for path, sha, lafmax, bg in with_clips:
        p = Path(path)
        assert p.exists()
        assert sha == audioio.sha256_file(p)
        assert lafmax > bg + 8.0
    # ring segments exist
    ring_files = list((tmp_path / "ring").glob("ring_*"))
    assert len(ring_files) >= 3
    store.close()
