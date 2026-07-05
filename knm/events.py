"""Bark-event detection and evidence clip capture.

Detection operates on completed 1-second metrics (adequate resolution for
on-time statistics; audio clips carry the fine detail):

* Rolling background = 10th percentile of the last `bg_window_s` seconds'
  LAeq (a live LA90 proxy).
* A second is 'triggered' when LAFmax > background + `onset_delta_db`
  AND LAFmax > `abs_min_lafmax_db` (absolute floor so very quiet nights
  don't fire on trivial fluctuations).
* Consecutive triggered seconds form an event; events separated by
  <= `merge_gap_s` untriggered seconds are merged.
* Each event gets an audio clip: `pre_roll_s` before onset to
  `post_roll_s` after end, capped at `max_clip_s`.

Everything is configurable under config key `events:`.
"""

from __future__ import annotations

import collections
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import audioio

log = logging.getLogger("knm.events")

DEFAULTS = {
    "enabled": True,
    "bg_window_s": 600,
    "bg_warmup_s": 60,
    "onset_delta_db": 10.0,
    "abs_min_lafmax_db": 40.0,
    "merge_gap_s": 2,
    "pre_roll_s": 5.0,
    "post_roll_s": 10.0,
    "max_clip_s": 60.0,
    "clips_dir": "~/.knm/clips",
    # Spectral gate: when enabled, a second only triggers if the fraction
    # of octave-band energy in the bark bands (250 Hz-2 kHz) is at least
    # min_bark_band_ratio. Leave disabled until tuned on real tagged events.
    "band_gate_enabled": False,
    "min_bark_band_ratio": 0.5,
}


@dataclass
class Event:
    start_ts: float
    end_ts: float
    lafmax: float
    laeq: float  # energy-average LAeq over the event seconds
    n_seconds: int
    background_db: float
    bark_band_ratio: float | None = None  # mean over event seconds
    _energy: float = field(default=0.0, repr=False)
    _ratio_sum: float = field(default=0.0, repr=False)
    _ratio_n: int = field(default=0, repr=False)


class BackgroundTracker:
    def __init__(self, window_s: int, warmup_s: int):
        self._laeqs = collections.deque(maxlen=window_s)
        self.warmup = warmup_s

    def add(self, laeq: float):
        self._laeqs.append(laeq)

    @property
    def ready(self) -> bool:
        return len(self._laeqs) >= self.warmup

    @property
    def level(self) -> float:
        return float(np.percentile(np.asarray(self._laeqs), 10))


class EventDetector:
    """Feed per-second metrics; emits finished Event objects."""

    def __init__(self, cfg: dict | None = None):
        c = {**DEFAULTS, **(cfg or {})}
        self.cfg = c
        self.bg = BackgroundTracker(int(c["bg_window_s"]), int(c["bg_warmup_s"]))
        self._current: Event | None = None
        self._gap = 0

    def add_second(self, ts: float, laeq: float, lafmax: float,
                   band_leq=None) -> Event | None:
        """Returns a completed Event when one closes, else None.

        band_leq: optional per-second octave-band Leq array; used for the
        spectral gate and the event's bark_band_ratio.
        """
        from .dsp import bark_band_ratio as _bbr

        ratio = None
        if band_leq is not None:
            import numpy as _np

            ratio = _bbr(_np.power(10.0, _np.asarray(band_leq) / 10.0))
        finished = None
        triggered = False
        if self.bg.ready:
            bg = self.bg.level
            triggered = (
                lafmax > bg + self.cfg["onset_delta_db"]
                and lafmax > self.cfg["abs_min_lafmax_db"]
            )
            if (triggered and self.cfg["band_gate_enabled"]
                    and ratio is not None
                    and ratio < self.cfg["min_bark_band_ratio"]):
                triggered = False
        if triggered:
            if self._current is None:
                self._current = Event(
                    start_ts=ts, end_ts=ts + 1, lafmax=lafmax, laeq=laeq,
                    n_seconds=1, background_db=self.bg.level,
                    _energy=10.0 ** (laeq / 10.0),
                )
            else:
                ev = self._current
                ev.end_ts = ts + 1
                ev.lafmax = max(ev.lafmax, lafmax)
                ev._energy += 10.0 ** (laeq / 10.0)
                ev.n_seconds += 1
            if ratio is not None:
                self._current._ratio_sum += ratio
                self._current._ratio_n += 1
            self._gap = 0
        else:
            # only quiet seconds feed the background (avoids barking
            # inflating its own threshold)
            self.bg.add(laeq)
            if self._current is not None:
                self._gap += 1
                if self._gap > self.cfg["merge_gap_s"]:
                    finished = self._close()
        return finished

    def _close(self) -> Event:
        ev = self._current
        ev.laeq = 10.0 * float(np.log10(ev._energy / ev.n_seconds + 1e-30))
        if ev._ratio_n:
            ev.bark_band_ratio = round(ev._ratio_sum / ev._ratio_n, 3)
        self._current = None
        self._gap = 0
        return ev

    def flush(self) -> Event | None:
        if self._current is not None:
            return self._close()
        return None


class ClipCapture:
    """Maintains a pre-roll buffer of raw audio and writes event clips.

    Driven by the engine: `add_block()` for every audio block (with its
    sample-clock timestamp), `on_event_start/end()` from detector state.
    """

    def __init__(self, fs: int, cfg: dict | None = None):
        c = {**DEFAULTS, **(cfg or {})}
        self.cfg = c
        self.fs = fs
        self.dir = Path(str(c["clips_dir"])).expanduser()
        maxlen_samples = int((c["pre_roll_s"] + 10) * fs)
        self._preroll: collections.deque = collections.deque()
        self._preroll_samples = 0
        self._preroll_max = maxlen_samples
        self._writer: audioio.AudioWriter | None = None
        self._writer_start_ts: float | None = None
        self._stop_after_ts: float | None = None
        self._clip_start_ts: float | None = None

    def add_block(self, ts: float, block: np.ndarray):
        if self._writer is not None:
            self._writer.write(block)
            dur = self._writer.frames / self.fs
            if (
                ts >= (self._stop_after_ts or np.inf)
                or dur >= self.cfg["max_clip_s"]
            ):
                return  # caller should call finish_clip(); flagged via ready
        else:
            self._preroll.append((ts, np.asarray(block, dtype=np.float32)))
            self._preroll_samples += len(block)
            while self._preroll_samples - len(self._preroll[0][1]) > self._preroll_max:
                old = self._preroll.popleft()
                self._preroll_samples -= len(old[1])

    def clip_should_close(self, now_ts: float) -> bool:
        if self._writer is None:
            return False
        if self._writer.frames / self.fs >= self.cfg["max_clip_s"]:
            return True
        return self._stop_after_ts is not None and now_ts >= self._stop_after_ts

    def start_clip(self, event_start_ts: float):
        if self._writer is not None:
            return
        day = time.strftime("%Y-%m-%d", time.localtime(event_start_ts))
        name = f"event_{int(event_start_ts)}{audioio.preferred_extension()}"
        path = self.dir / day / name
        self._writer = audioio.AudioWriter(path, self.fs)
        # write pre-roll from buffer
        want_from = event_start_ts - self.cfg["pre_roll_s"]
        wrote_from = event_start_ts
        for ts, block in self._preroll:
            if ts + len(block) / self.fs < want_from:
                continue
            wrote_from = min(wrote_from, ts)
            self._writer.write(block)
        self._preroll.clear()
        self._preroll_samples = 0
        self._writer_start_ts = wrote_from
        self._clip_start_ts = wrote_from
        self._stop_after_ts = None

    def schedule_close(self, event_end_ts: float):
        self._stop_after_ts = event_end_ts + self.cfg["post_roll_s"]

    def finish_clip(self) -> tuple[Path, float, str] | None:
        """Close the writer; returns (path, clip_start_ts, sha256)."""
        if self._writer is None:
            return None
        path = self._writer.close()
        self._writer = None
        digest = audioio.sha256_file(path)
        start = self._clip_start_ts
        self._clip_start_ts = None
        self._stop_after_ts = None
        return path, start, digest

    @property
    def recording(self) -> bool:
        return self._writer is not None
