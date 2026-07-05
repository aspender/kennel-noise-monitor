"""Rolling raw-audio ring buffer on disk.

Writes 900-second segment files (FLAC if available, else WAV) named by their
UTC start sample-timestamp, and prunes segments older than the retention
window. `extract()` pulls an arbitrary time range into a standalone clip.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from . import audioio

log = logging.getLogger("knm.ring")

DEFAULTS = {
    "enabled": True,
    "dir": "~/.knm/ring",
    "retention_hours": 48,
    "segment_s": 900,
}


class RingWriter:
    def __init__(self, fs: int, cfg: dict | None = None):
        c = {**DEFAULTS, **(cfg or {})}
        self.cfg = c
        self.fs = fs
        self.dir = Path(str(c["dir"])).expanduser()
        self.dir.mkdir(parents=True, exist_ok=True)
        self._writer: audioio.AudioWriter | None = None
        self._segment_start: float | None = None
        self._last_prune = 0.0

    def _segment_path(self, ts: float) -> Path:
        # millisecond precision so extraction windows stay aligned
        return self.dir / f"ring_{int(ts * 1000)}{audioio.preferred_extension()}"

    def add_block(self, ts: float, block: np.ndarray):
        if self._writer is None:
            self._segment_start = ts
            self._writer = audioio.AudioWriter(self._segment_path(ts), self.fs)
        self._writer.write(block)
        if self._writer.frames >= self.cfg["segment_s"] * self.fs:
            self._writer.close()
            self._writer = None
        if time.time() - self._last_prune > 600:
            self.prune()
            self._last_prune = time.time()

    def close(self):
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def prune(self):
        cutoff = time.time() - self.cfg["retention_hours"] * 3600
        n = 0
        for f in self.dir.glob("ring_*"):
            try:
                start = int(f.stem.split("_")[1]) / 1000.0
            except (IndexError, ValueError):
                continue
            if start + self.cfg["segment_s"] < cutoff:
                f.unlink(missing_ok=True)
                n += 1
        if n:
            log.info("pruned %d ring segments", n)

    # -- extraction ---------------------------------------------------------

    def segments(self) -> list[tuple[float, Path]]:
        out = []
        for f in sorted(self.dir.glob("ring_*")):
            try:
                out.append((int(f.stem.split("_")[1]) / 1000.0, f))
            except (IndexError, ValueError):
                continue
        return out

    def extract(self, from_ts: float, to_ts: float, out_path: str | Path
                ) -> tuple[Path, str] | None:
        """Copy [from_ts, to_ts) into a standalone clip. Returns
        (path, sha256) or None if no overlapping audio exists."""
        self.close()
        pieces = []
        for seg_start, f in self.segments():
            x, fs = audioio.read_audio(f)
            seg_end = seg_start + len(x) / fs
            if seg_end <= from_ts or seg_start >= to_ts:
                continue
            i0 = max(0, int((from_ts - seg_start) * fs))
            i1 = min(len(x), int((to_ts - seg_start) * fs))
            if i1 > i0:
                pieces.append(x[i0:i1])
        if not pieces:
            return None
        w = audioio.AudioWriter(out_path, self.fs)
        w.write(np.concatenate(pieces))
        path = w.close()
        return path, audioio.sha256_file(path)
