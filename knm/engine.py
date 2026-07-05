"""Logger engine: wires source -> DSP -> storage -> aggregation, plus
Phase 2 event detection, evidence clips, ring buffer, and weather polling.

Responsibilities: timestamping on the sample clock anchored to wall clock,
gap logging on source failure, periodic commits, graceful shutdown, and
automatic source restart with backoff.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import tempfile
import time
from pathlib import Path

from . import aggregate, capture, dsp
from .events import ClipCapture, EventDetector
from .ring import RingWriter
from .storage import Store
from .weather import WeatherPoller

log = logging.getLogger("knm.engine")

# Commit frequently: with WAL + synchronous=NORMAL commits are cheap, and a
# long-open write transaction would block dashboard writes (diary notes,
# tags) into a "database is locked" error.
COMMIT_EVERY_S = 1
RESTART_BACKOFF_S = [1, 2, 5, 10, 30, 60]


class Engine:
    def __init__(self, store: Store, source_factory, fs: int,
                 session_id: int, cal_offset_db: float, cfg: dict | None = None):
        cfg = cfg or {}
        self.store = store
        self.source_factory = source_factory
        self.fs = fs
        self.session_id = session_id
        self.cal_offset_db = cal_offset_db
        self.bands_enabled = cfg.get("bands", {}).get("enabled", True)
        mic_filter = None
        mic_cal_file = (cfg.get("mic_cal") or {}).get("file")
        if mic_cal_file:
            from .miccal import MicCompensator

            p = Path(str(mic_cal_file)).expanduser()
            if p.exists():
                mic_filter = MicCompensator(p, fs)
                store.log_event("mic_cal_loaded", {
                    "file": str(p),
                    "sensitivity_dbv_pa": mic_filter.sensitivity_dbv_pa,
                    "points": len(mic_filter.freqs),
                })
            else:
                log.warning("mic_cal file %s not found — running "
                            "uncompensated", p)
                store.log_event("mic_cal_missing", str(p))
        self.processor = dsp.MetricsProcessor(
            fs, cal_offset_db, octave_bands=self.bands_enabled,
            mic_filter=mic_filter)
        self.accumulator = aggregate.IntervalAccumulator(
            session_id, cal_offset_db
        )
        # Phase 2 components (each individually switchable in config)
        ev_cfg = cfg.get("events", {})
        self.detector = EventDetector(ev_cfg) if ev_cfg.get("enabled", True) \
            else None
        self.clips = ClipCapture(fs, ev_cfg) if self.detector else None
        ring_cfg = cfg.get("ring", {})
        self.ring = RingWriter(fs, ring_cfg) if ring_cfg.get("enabled", True) \
            else None
        wx_cfg = cfg.get("weather", {})
        self.weather = WeatherPoller(store, wx_cfg) \
            if wx_cfg.get("enabled", True) else None
        self._pending_clip_events: list[int] = []
        self._stop = False
        self._seconds_written = 0
        self.live_file = Path(str(
            cfg.get("live_file", "~/.knm/live.json"))).expanduser()
        self.live_file.parent.mkdir(parents=True, exist_ok=True)

    def request_stop(self, *_):
        self._stop = True

    def install_signal_handlers(self):
        signal.signal(signal.SIGINT, self.request_stop)
        signal.signal(signal.SIGTERM, self.request_stop)

    # ------------------------------------------------------------------

    def _write_live(self, sec_start: float, m: dsp.SecondMetrics):
        """Atomically update live.json for the dashboard."""
        data = {
            "ok": True,
            "ts": sec_start,
            "laeq": round(m.laeq, 1),
            "lafmax": round(m.lafmax, 1),
            "background": round(self.detector.bg.level, 1)
            if self.detector and self.detector.bg.ready else None,
            "event_active": bool(self.detector and self.detector._current),
            "recording_clip": bool(self.clips and self.clips.recording),
            "session_id": self.session_id,
            "cal_offset_db": self.cal_offset_db,
        }
        try:
            fd, tmp = tempfile.mkstemp(dir=str(self.live_file.parent))
            with os.fdopen(fd, "w") as f:
                json.dump(data, f)
            os.replace(tmp, self.live_file)
        except OSError:  # never let live-status break logging
            pass

    def _handle_second(self, sec_start: float, m: dsp.SecondMetrics):
        self.store.write_second(sec_start, self.session_id, m)
        if m.band_leq is not None:
            self.store.write_second_bands(sec_start, m.band_leq)
        self._write_live(sec_start, m)
        finished = self.accumulator.add_second(sec_start, m)
        if finished:
            self.store.write_interval(finished)
            log.info(
                "interval %s LAeq=%.1f LA90=%.1f LAFmax=%.1f n=%d",
                time.strftime("%Y-%m-%d %H:%M",
                              time.localtime(finished["ts_utc"])),
                finished["laeq"], finished["la90"], finished["lafmax"],
                finished["n_seconds"],
            )
        if self.detector is None:
            return
        was_active = self.detector._current is not None
        ev = self.detector.add_second(sec_start, m.laeq, m.lafmax,
                                      band_leq=m.band_leq)
        now_active = self.detector._current is not None
        if now_active and not was_active and self.clips:
            self.clips.start_clip(self.detector._current.start_ts)
        if ev is not None:
            eid = self.store.write_event(self.session_id, ev)
            self._pending_clip_events.append(eid)
            log.info("event #%d %.0fs LAFmax=%.1f (bg %.1f)",
                     eid, ev.end_ts - ev.start_ts, ev.lafmax,
                     ev.background_db)
            if self.clips:
                self.clips.schedule_close(ev.end_ts)

    def _maybe_close_clip(self, now_ts: float):
        if self.clips and self.clips.clip_should_close(now_ts):
            # don't close while a new event is active on the same clip
            if self.detector and self.detector._current is not None:
                return
            res = self.clips.finish_clip()
            if res and self._pending_clip_events:
                path, clip_start, digest = res
                self.store.attach_clip(
                    self._pending_clip_events, str(path), clip_start, digest
                )
                log.info("clip %s (%d events, sha256 %s…)",
                         path.name, len(self._pending_clip_events),
                         digest[:12])
                self._pending_clip_events = []

    def _run_stream(self):
        """Run one stream until failure/EOF. Returns 'eof' or raises."""
        with self.source_factory() as src:
            anchor = time.time()
            samples_in = 0       # samples read from source
            samples_done = 0     # samples consumed into completed seconds
            self.store.log_event("stream_start", {"anchor_utc": anchor})
            last_commit = time.time()
            while not self._stop:
                block = src.read()
                block_ts = anchor + samples_in / self.fs
                samples_in += len(block)
                if self.ring:
                    self.ring.add_block(block_ts, block)
                if self.clips:
                    self.clips.add_block(block_ts, block)
                    self._maybe_close_clip(block_ts)
                for m in self.processor.process(block):
                    sec_start = anchor + samples_done / self.fs
                    self._handle_second(sec_start, m)
                    samples_done += self.fs
                    self._seconds_written += 1
                if time.time() - last_commit >= COMMIT_EVERY_S:
                    self.store.commit()
                    last_commit = time.time()
                drift = time.time() - (anchor + samples_in / self.fs)
                if abs(drift) > 2.0 and samples_in > self.fs:
                    self.store.log_event(
                        "clock_drift", {"drift_s": round(drift, 3)}
                    )
        return "eof"

    def _shutdown_flush(self):
        row = self.accumulator.flush()
        if row:
            self.store.write_interval(row)
        if self.detector:
            ev = self.detector.flush()
            if ev is not None:
                eid = self.store.write_event(self.session_id, ev)
                self._pending_clip_events.append(eid)
        if self.clips and self.clips.recording:
            res = self.clips.finish_clip()
            if res and self._pending_clip_events:
                path, clip_start, digest = res
                self.store.attach_clip(
                    self._pending_clip_events, str(path), clip_start, digest
                )
                self._pending_clip_events = []
        if self.ring:
            self.ring.close()
        if self.weather:
            self.weather.stop()

    def run(self):
        if self.weather:
            self.weather.start()
        backoff_idx = 0
        while not self._stop:
            started = time.time()
            try:
                if self._run_stream() == "eof":
                    log.info("source EOF")
                    break
            except EOFError:
                log.info("source EOF")
                break
            except capture.SourceError as e:
                gap_start = time.time()
                wait = RESTART_BACKOFF_S[
                    min(backoff_idx, len(RESTART_BACKOFF_S) - 1)
                ]
                if time.time() - started > 300:
                    backoff_idx = 0
                    wait = RESTART_BACKOFF_S[0]
                log.warning("source error: %s — restarting in %ss", e, wait)
                if not self._stop:
                    time.sleep(wait)
                self.store.write_gap(gap_start, time.time(), str(e))
                backoff_idx += 1
            except Exception as e:  # unexpected: log and re-raise
                self.store.log_event("engine_error", str(e))
                self._shutdown_flush()
                raise
        self._shutdown_flush()
        self.store.log_event(
            "engine_stop", {"seconds_written": self._seconds_written}
        )
        self.store.commit()
        log.info("stopped; %d seconds written", self._seconds_written)
