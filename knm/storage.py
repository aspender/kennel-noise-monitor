"""SQLite storage layer.

Schema principles: append-only for measurement data; every config-affecting
event (session, calibration, gap) is a row; WAL mode so the dashboard can
read while the logger writes.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;   -- recommended with WAL: commits are cheap & safe
PRAGMA busy_timeout=15000;   -- wait up to 15 s for a competing writer

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_utc REAL NOT NULL,
    ended_utc REAL,
    position_id TEXT NOT NULL,
    description TEXT,
    mic_height_m REAL,
    weather_protection TEXT,
    gain_note TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS calibrations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc REAL NOT NULL,
    session_id INTEGER,
    ref_level_db REAL NOT NULL,        -- calibrator nominal, e.g. 94.0
    measured_dbfs REAL NOT NULL,       -- unweighted Leq of tone re FS
    offset_db REAL NOT NULL,           -- ref - measured
    drift_from_previous_db REAL,
    kind TEXT NOT NULL DEFAULT 'check',-- 'initial' | 'check'
    calibrator_serial TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS seconds (
    ts_utc REAL PRIMARY KEY,           -- start of the second
    session_id INTEGER NOT NULL,
    laeq REAL NOT NULL,
    lafmax REAL NOT NULL,
    lafmin REAL NOT NULL,
    lcpeak REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS intervals (
    ts_utc REAL PRIMARY KEY,           -- start of 15-min interval (clock aligned)
    session_id INTEGER NOT NULL,
    laeq REAL,
    lafmax REAL,
    la90 REAL,
    la50 REAL,
    la10 REAL,
    n_seconds INTEGER NOT NULL,
    complete INTEGER NOT NULL,         -- 1 if >= 890 of 900 s captured
    rebuilt INTEGER NOT NULL DEFAULT 0,-- 1 if LA percentiles approximated from 1-s data
    cal_offset_db REAL
);

CREATE TABLE IF NOT EXISTS gaps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_utc REAL NOT NULL,
    ended_utc REAL NOT NULL,
    reason TEXT
);

CREATE TABLE IF NOT EXISTS events_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc REAL NOT NULL,
    kind TEXT NOT NULL,
    detail TEXT
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    start_utc REAL NOT NULL,
    end_utc REAL NOT NULL,
    n_seconds INTEGER NOT NULL,
    lafmax REAL NOT NULL,
    laeq REAL NOT NULL,
    background_db REAL,
    clip_path TEXT,
    clip_start_utc REAL,
    clip_sha256 TEXT,
    label TEXT,                        -- e.g. 'bark' | 'other' (manual, Phase 4 ML)
    redacted INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS weather (
    ts_utc REAL PRIMARY KEY,
    temperature_c REAL,
    wind_ms REAL,
    wind_dir_deg REAL,
    precip_mm REAL,
    excluded INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS diary (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc REAL NOT NULL,              -- when the observation applies
    created_utc REAL NOT NULL,         -- when it was entered
    text TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS second_bands (
    ts_utc REAL PRIMARY KEY,           -- start of the second
    b63 REAL, b125 REAL, b250 REAL, b500 REAL,
    b1000 REAL, b2000 REAL, b4000 REAL, b8000 REAL
);

CREATE TABLE IF NOT EXISTS tags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    created_utc REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS event_tags (
    event_id INTEGER NOT NULL,
    tag_id INTEGER NOT NULL,
    PRIMARY KEY (event_id, tag_id)
);

CREATE INDEX IF NOT EXISTS idx_seconds_session ON seconds(session_id);
CREATE INDEX IF NOT EXISTS idx_intervals_session ON intervals(session_id);
CREATE INDEX IF NOT EXISTS idx_events_start ON events(start_utc);
CREATE INDEX IF NOT EXISTS idx_event_tags_tag ON event_tags(tag_id);
"""

DEFAULT_TAGS = ["bark", "howl", "person", "vehicle", "aircraft", "other"]


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), timeout=15.0)
        self.db.executescript(SCHEMA)
        self.db.commit()
        self._seed_tags_and_migrate_labels()
        self._ensure_column("events", "bark_band_ratio", "REAL")
        self._ensure_column("events", "bark_score", "REAL")
        self._ensure_column("events", "class_scores", "TEXT")
        self._ensure_column("events", "peak_class", "TEXT")
        self._ensure_column("events", "peak_class_score", "REAL")

    def _ensure_column(self, table: str, column: str, decl: str):
        cols = [r[1] for r in self.db.execute(f"PRAGMA table_info({table})")]
        if column not in cols:
            self.db.execute(
                f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
            self.db.commit()

    def _seed_tags_and_migrate_labels(self):
        now = time.time()
        self.db.executemany(
            "INSERT OR IGNORE INTO tags (name, created_utc) VALUES (?,?)",
            [(n, now) for n in DEFAULT_TAGS],
        )
        # one-time migration of legacy events.label values into event_tags
        rows = self.db.execute(
            "SELECT id, label FROM events WHERE label IS NOT NULL"
            " AND label != ''").fetchall()
        for eid, label in rows:
            tid = self.ensure_tag(label.strip().lower(), commit=False)
            self.db.execute(
                "INSERT OR IGNORE INTO event_tags (event_id, tag_id)"
                " VALUES (?,?)", (eid, tid))
            self.db.execute(
                "UPDATE events SET label=NULL WHERE id=?", (eid,))
        self.db.commit()

    # -- tags ----------------------------------------------------------------

    def ensure_tag(self, name: str, commit: bool = True) -> int:
        name = name.strip().lower()
        if not name:
            raise ValueError("empty tag name")
        self.db.execute(
            "INSERT OR IGNORE INTO tags (name, created_utc) VALUES (?,?)",
            (name, time.time()))
        tid = self.db.execute(
            "SELECT id FROM tags WHERE name=?", (name,)).fetchone()[0]
        if commit:
            self.db.commit()
        return int(tid)

    def list_tags(self) -> list[dict]:
        return [
            {"id": r[0], "name": r[1], "uses": r[2]}
            for r in self.db.execute(
                "SELECT t.id, t.name, COUNT(et.event_id) FROM tags t"
                " LEFT JOIN event_tags et ON et.tag_id=t.id"
                " GROUP BY t.id ORDER BY t.name")
        ]

    def tag_event(self, event_id: int, name: str) -> None:
        tid = self.ensure_tag(name, commit=False)
        self.db.execute(
            "INSERT OR IGNORE INTO event_tags (event_id, tag_id)"
            " VALUES (?,?)", (event_id, tid))
        self.db.commit()

    def untag_event(self, event_id: int, name: str) -> None:
        self.db.execute(
            "DELETE FROM event_tags WHERE event_id=? AND tag_id="
            "(SELECT id FROM tags WHERE name=?)",
            (event_id, name.strip().lower()))
        self.db.commit()

    def event_tags(self, event_id: int) -> list[str]:
        return [r[0] for r in self.db.execute(
            "SELECT t.name FROM event_tags et JOIN tags t ON t.id=et.tag_id"
            " WHERE et.event_id=? ORDER BY t.name", (event_id,))]

    # -- sessions -----------------------------------------------------------

    def start_session(self, position_id: str, description: str = "",
                      mic_height_m: float | None = None,
                      weather_protection: str = "", gain_note: str = "",
                      notes: str = "") -> int:
        cur = self.db.execute(
            "INSERT INTO sessions (started_utc, position_id, description,"
            " mic_height_m, weather_protection, gain_note, notes)"
            " VALUES (?,?,?,?,?,?,?)",
            (time.time(), position_id, description, mic_height_m,
             weather_protection, gain_note, notes),
        )
        self.db.commit()
        return int(cur.lastrowid)

    def end_session(self, session_id: int):
        self.db.execute(
            "UPDATE sessions SET ended_utc=? WHERE id=? AND ended_utc IS NULL",
            (time.time(), session_id),
        )
        self.db.commit()

    def active_session(self):
        row = self.db.execute(
            "SELECT id, position_id, description FROM sessions"
            " WHERE ended_utc IS NULL ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return row

    # -- calibration --------------------------------------------------------

    def latest_calibration(self):
        return self.db.execute(
            "SELECT id, ts_utc, offset_db FROM calibrations"
            " ORDER BY ts_utc DESC LIMIT 1"
        ).fetchone()

    def add_calibration(self, ref_level_db: float, measured_dbfs: float,
                        session_id: int | None, kind: str = "check",
                        calibrator_serial: str = "", notes: str = "") -> tuple[float, float | None]:
        offset = ref_level_db - measured_dbfs
        prev = self.latest_calibration()
        drift = None if prev is None else offset - prev[2]
        self.db.execute(
            "INSERT INTO calibrations (ts_utc, session_id, ref_level_db,"
            " measured_dbfs, offset_db, drift_from_previous_db, kind,"
            " calibrator_serial, notes) VALUES (?,?,?,?,?,?,?,?,?)",
            (time.time(), session_id, ref_level_db, measured_dbfs, offset,
             drift, kind, calibrator_serial, notes),
        )
        self.db.commit()
        return offset, drift

    # -- measurement data ---------------------------------------------------

    def write_second(self, ts_utc: float, session_id: int, m):
        self.db.execute(
            "INSERT OR REPLACE INTO seconds"
            " (ts_utc, session_id, laeq, lafmax, lafmin, lcpeak)"
            " VALUES (?,?,?,?,?,?)",
            (ts_utc, session_id, m.laeq, m.lafmax, m.lafmin, m.lcpeak),
        )

    def write_interval(self, row: dict):
        self.db.execute(
            "INSERT OR REPLACE INTO intervals (ts_utc, session_id, laeq,"
            " lafmax, la90, la50, la10, n_seconds, complete, rebuilt,"
            " cal_offset_db) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (row["ts_utc"], row["session_id"], row["laeq"], row["lafmax"],
             row["la90"], row["la50"], row["la10"], row["n_seconds"],
             row["complete"], row.get("rebuilt", 0), row.get("cal_offset_db")),
        )
        self.db.commit()

    def write_gap(self, started_utc: float, ended_utc: float, reason: str):
        self.db.execute(
            "INSERT INTO gaps (started_utc, ended_utc, reason) VALUES (?,?,?)",
            (started_utc, ended_utc, reason),
        )
        self.db.commit()

    def write_second_bands(self, ts_utc: float, band_leq):
        self.db.execute(
            "INSERT OR REPLACE INTO second_bands (ts_utc, b63, b125, b250,"
            " b500, b1000, b2000, b4000, b8000) VALUES (?,?,?,?,?,?,?,?,?)",
            (ts_utc, *[round(float(v), 2) for v in band_leq]),
        )

    def write_event(self, session_id: int, ev) -> int:
        cur = self.db.execute(
            "INSERT INTO events (session_id, start_utc, end_utc, n_seconds,"
            " lafmax, laeq, background_db, bark_band_ratio)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (session_id, ev.start_ts, ev.end_ts, ev.n_seconds, ev.lafmax,
             ev.laeq, ev.background_db,
             getattr(ev, "bark_band_ratio", None)),
        )
        self.db.commit()
        return int(cur.lastrowid)

    def set_bark_score(self, event_id: int, score: float):
        self.db.execute("UPDATE events SET bark_score=? WHERE id=?",
                        (score, event_id))
        self.db.commit()

    def set_event_analysis(self, event_id: int, class_scores_json: str,
                           peak_class: str | None,
                           peak_class_score: float | None):
        self.db.execute(
            "UPDATE events SET class_scores=?, peak_class=?,"
            " peak_class_score=? WHERE id=?",
            (class_scores_json, peak_class, peak_class_score, event_id))
        self.db.commit()

    def attach_clip(self, event_ids: list[int], path: str,
                    clip_start_utc: float, sha256: str):
        self.db.executemany(
            "UPDATE events SET clip_path=?, clip_start_utc=?, clip_sha256=?"
            " WHERE id=?",
            [(path, clip_start_utc, sha256, i) for i in event_ids],
        )
        self.db.commit()

    def redact_event(self, event_id: int) -> str | None:
        row = self.db.execute(
            "SELECT clip_path FROM events WHERE id=?", (event_id,)
        ).fetchone()
        self.db.execute(
            "UPDATE events SET redacted=1, clip_path=NULL, clip_sha256=NULL"
            " WHERE id=?", (event_id,),
        )
        self.db.commit()
        return row[0] if row else None

    def write_weather(self, row: dict):
        self.db.execute(
            "INSERT OR REPLACE INTO weather (ts_utc, temperature_c, wind_ms,"
            " wind_dir_deg, precip_mm, excluded) VALUES (?,?,?,?,?,?)",
            (row["ts_utc"], row.get("temperature_c"), row.get("wind_ms"),
             row.get("wind_dir_deg"), row.get("precip_mm"),
             row.get("excluded", 0)),
        )
        self.db.commit()

    def add_diary(self, text: str, ts_utc: float | None = None) -> int:
        now = time.time()
        cur = self.db.execute(
            "INSERT INTO diary (ts_utc, created_utc, text) VALUES (?,?,?)",
            (ts_utc if ts_utc is not None else now, now, text),
        )
        self.db.commit()
        return int(cur.lastrowid)

    def log_event(self, kind: str, detail: dict | str):
        if isinstance(detail, dict):
            detail = json.dumps(detail)
        self.db.execute(
            "INSERT INTO events_log (ts_utc, kind, detail) VALUES (?,?,?)",
            (time.time(), kind, detail),
        )
        self.db.commit()

    def commit(self):
        self.db.commit()

    def close(self):
        self.db.commit()
        self.db.close()
