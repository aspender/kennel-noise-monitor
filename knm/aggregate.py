"""Clock-aligned 15-minute interval aggregation.

Intervals align to Europe/London quarter hours (…:00, :15, :30, :45) so
results map directly onto ProPG assessment periods; timestamps are stored
in UTC.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np

from . import dsp

LOCAL_TZ = ZoneInfo("Europe/London")
INTERVAL_S = 900
COMPLETE_THRESHOLD = 890  # seconds present for interval to count as complete
EPS = 1e-30


def interval_start(ts_utc: float) -> float:
    """UTC timestamp of the start of the local-clock quarter hour containing
    ts_utc.  (Quarter hours coincide in UTC and local time except during the
    DST changeover hour; aligning on local clock keeps assessment periods
    correct.)"""
    dt = datetime.fromtimestamp(ts_utc, tz=timezone.utc).astimezone(LOCAL_TZ)
    aligned = dt.replace(minute=(dt.minute // 15) * 15, second=0, microsecond=0)
    return aligned.astimezone(timezone.utc).timestamp()


class IntervalAccumulator:
    """Accumulates SecondMetrics into clock-aligned 15-min interval rows."""

    def __init__(self, session_id: int, cal_offset_db: float | None = None):
        self.session_id = session_id
        self.cal_offset_db = cal_offset_db
        self._start: float | None = None
        self._reset()

    def _reset(self):
        self._energy_sum = 0.0
        self._n = 0
        self._lafmax = -math.inf
        self._hist = np.zeros(dsp.HIST_N, dtype=np.int64)

    def _finalize(self) -> dict:
        laeq = 10.0 * math.log10(self._energy_sum / self._n + EPS)
        row = {
            "ts_utc": self._start,
            "session_id": self.session_id,
            "laeq": laeq,
            "lafmax": self._lafmax,
            "la90": dsp.hist_percentile(self._hist, 10.0),
            "la50": dsp.hist_percentile(self._hist, 50.0),
            "la10": dsp.hist_percentile(self._hist, 90.0),
            "n_seconds": self._n,
            "complete": 1 if self._n >= COMPLETE_THRESHOLD else 0,
            "rebuilt": 0,
            "cal_offset_db": self.cal_offset_db,
        }
        self._reset()
        return row

    def add_second(self, ts_utc: float, m: dsp.SecondMetrics) -> dict | None:
        """Add one second; returns a finished interval row when the second
        belongs to a new interval, else None."""
        start = interval_start(ts_utc)
        finished = None
        if self._start is None:
            self._start = start
        elif start != self._start:
            if self._n > 0:
                finished = self._finalize()
            self._start = start
        self._energy_sum += 10.0 ** (m.laeq / 10.0)
        self._n += 1
        self._lafmax = max(self._lafmax, m.lafmax)
        self._hist += m.laf_hist
        return finished

    def flush(self) -> dict | None:
        """Finalize the current partial interval (shutdown)."""
        if self._start is not None and self._n > 0:
            row = self._finalize()
            self._start = None
            return row
        return None


def rebuild_intervals(store, session_id: int | None = None):
    """Rebuild missing interval rows from 1-s data after a crash.

    LA90/LA10/LA50 are approximated from the distribution of 1-s LAeq values
    (no LAF histogram survives a crash) and rows are flagged rebuilt=1.
    """
    q = "SELECT ts_utc, session_id, laeq, lafmax FROM seconds"
    args: tuple = ()
    if session_id is not None:
        q += " WHERE session_id=?"
        args = (session_id,)
    rows = store.db.execute(q + " ORDER BY ts_utc", args).fetchall()
    existing = {
        r[0] for r in store.db.execute("SELECT ts_utc FROM intervals").fetchall()
    }
    by_interval: dict[float, list] = {}
    for ts, sid, laeq, lafmax in rows:
        st = interval_start(ts)
        if st in existing:
            continue
        by_interval.setdefault(st, []).append((sid, laeq, lafmax))

    n_written = 0
    for st, secs in sorted(by_interval.items()):
        laeqs = np.array([s[1] for s in secs])
        row = {
            "ts_utc": st,
            "session_id": secs[0][0],
            "laeq": 10.0 * math.log10(np.mean(10.0 ** (laeqs / 10.0)) + EPS),
            "lafmax": max(s[2] for s in secs),
            "la90": float(np.percentile(laeqs, 10)),
            "la50": float(np.percentile(laeqs, 50)),
            "la10": float(np.percentile(laeqs, 90)),
            "n_seconds": len(secs),
            "complete": 1 if len(secs) >= COMPLETE_THRESHOLD else 0,
            "rebuilt": 1,
            "cal_offset_db": None,
        }
        store.write_interval(row)
        n_written += 1
    return n_written
