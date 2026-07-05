"""Local web dashboard (stdlib HTTP server, no extra dependencies).

Run with `knm dashboard` (default http://127.0.0.1:8321). Reads the SQLite
database (WAL: safe while the logger writes) and the engine's live.json.

Endpoints:
  GET  /                       single-page UI
  GET  /m                      mobile quick-diary page (bedside use)
  GET  /api/presets            quick-note preset texts (config: diary_presets)
  GET  /api/live               current levels (from live.json)
  GET  /api/status             capture health / calibration / disk / weather
  GET  /api/day?date=YYYY-MM-DD  intervals + events + diary for a local day
  GET  /api/history?days=N     per-day and hour-of-day aggregates (heatmap)
  GET  /api/events?days=N      event list
  GET  /clip/<event_id>        audio clip for an event
  GET  /api/tags               tag list with usage counts
  POST /api/tags               {"name": "..."} create a tag
  POST /api/event/<id>/tags    {"add": "name"} or {"remove": "name"}
                               (add creates the tag if it doesn't exist)
  POST /api/event/<id>/redact
  POST /api/diary              {"text": "...", "ts": optional epoch}
"""

from __future__ import annotations

import json
import logging
import shutil
import sqlite3
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

log = logging.getLogger("knm.dashboard")

STATIC_DIR = Path(__file__).parent / "static"

DEFAULT_PRESETS = ["Very loud", "Woken up", "Too early", "Too late"]


def day_bounds(date_str: str | None) -> tuple[float, float, str]:
    """Local-day [start, end) epoch bounds."""
    if date_str:
        t0 = time.mktime(time.strptime(date_str, "%Y-%m-%d"))
    else:
        date_str = time.strftime("%Y-%m-%d")
        t0 = time.mktime(time.strptime(date_str, "%Y-%m-%d"))
    return t0, t0 + 86400, date_str


class Api:
    """Query layer; opens a fresh read connection per call (thread-safe)."""

    def __init__(self, db_path: str, live_file: str, cfg: dict):
        self.db_path = db_path
        self.live_file = Path(live_file).expanduser()
        self.cfg = cfg

    def _db(self):
        con = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True,
                              timeout=15.0)
        con.execute("PRAGMA busy_timeout=15000")
        con.row_factory = sqlite3.Row
        return con

    def _db_rw(self):
        con = sqlite3.connect(self.db_path, timeout=15.0)
        con.execute("PRAGMA busy_timeout=15000")
        con.row_factory = sqlite3.Row
        return con

    @staticmethod
    def _retry_locked(fn, attempts: int = 4, wait_s: float = 0.5):
        """Belt-and-braces retry for transient 'database is locked'."""
        for i in range(attempts):
            try:
                return fn()
            except sqlite3.OperationalError as e:
                if "locked" not in str(e).lower() or i == attempts - 1:
                    raise
                log.warning("db locked, retrying (%d/%d)", i + 1, attempts)
                time.sleep(wait_s * (i + 1))

    def _attach_tags(self, con, events: list[dict]):
        if not events:
            return
        ids = [e["id"] for e in events]
        ph = ",".join("?" * len(ids))
        rows = con.execute(
            f"SELECT et.event_id, t.name FROM event_tags et"
            f" JOIN tags t ON t.id=et.tag_id WHERE et.event_id IN ({ph})"
            " ORDER BY t.name", ids).fetchall()
        by_ev: dict[int, list[str]] = {}
        for r in rows:
            by_ev.setdefault(r["event_id"], []).append(r["name"])
        for e in events:
            e["tags"] = by_ev.get(e["id"], [])
            e.pop("label", None)  # legacy column, superseded by tags

    # -- reads ---------------------------------------------------------

    def live(self) -> dict:
        try:
            with open(self.live_file) as f:
                data = json.load(f)
            data["age_s"] = round(time.time() - data.get("ts", 0), 1)
            return data
        except (FileNotFoundError, json.JSONDecodeError):
            return {"ok": False, "reason": "no live data (logger not running?)"}

    def status(self) -> dict:
        con = self._db()
        try:
            last_sec = con.execute("SELECT MAX(ts_utc) FROM seconds").fetchone()[0]
            cal = con.execute(
                "SELECT ts_utc, offset_db, drift_from_previous_db FROM"
                " calibrations ORDER BY ts_utc DESC LIMIT 1").fetchone()
            sess = con.execute(
                "SELECT id, position_id, started_utc FROM sessions"
                " WHERE ended_utc IS NULL ORDER BY id DESC LIMIT 1").fetchone()
            t0, _, _ = day_bounds(None)
            gaps_today = con.execute(
                "SELECT COUNT(*), COALESCE(SUM(ended_utc-started_utc),0)"
                " FROM gaps WHERE started_utc>=?", (t0,)).fetchone()
            wx = con.execute(
                "SELECT * FROM weather ORDER BY ts_utc DESC LIMIT 1").fetchone()
        finally:
            con.close()
        du = shutil.disk_usage(Path(self.db_path).parent)
        return {
            "now": time.time(),
            "last_second_utc": last_sec,
            "capture_alive": bool(last_sec and time.time() - last_sec < 30),
            "session": dict(sess) if sess else None,
            "calibration": dict(cal) if cal else None,
            "gaps_today": {"count": gaps_today[0],
                           "total_s": round(gaps_today[1], 1)},
            "disk_free_gb": round(du.free / 1e9, 1),
            "weather": dict(wx) if wx else None,
        }

    def day(self, date_str: str | None) -> dict:
        t0, t1, date_str = day_bounds(date_str)
        con = self._db()
        try:
            intervals = [dict(r) for r in con.execute(
                "SELECT * FROM intervals WHERE ts_utc>=? AND ts_utc<?"
                " ORDER BY ts_utc", (t0, t1))]
            events = [dict(r) for r in con.execute(
                "SELECT * FROM events WHERE start_utc>=? AND start_utc<?"
                " ORDER BY start_utc", (t0, t1))]
            diary = [dict(r) for r in con.execute(
                "SELECT * FROM diary WHERE ts_utc>=? AND ts_utc<?"
                " ORDER BY ts_utc", (t0, t1))]
            weather = [dict(r) for r in con.execute(
                "SELECT * FROM weather WHERE ts_utc>=? AND ts_utc<?"
                " ORDER BY ts_utc", (t0, t1))]
            self._attach_tags(con, events)
        finally:
            con.close()
        for e in events:
            e["has_clip"] = bool(e["clip_path"]) and not e["redacted"]
            e.pop("clip_path", None)
        on_time = sum(e["end_utc"] - e["start_utc"] for e in events)
        return {"date": date_str, "intervals": intervals, "events": events,
                "diary": diary, "weather": weather,
                "on_time_s": round(on_time, 1)}

    def history(self, days: int) -> dict:
        now = time.time()
        t0 = day_bounds(time.strftime("%Y-%m-%d",
                        time.localtime(now - (days - 1) * 86400)))[0]
        con = self._db()
        try:
            events = con.execute(
                "SELECT start_utc, end_utc, lafmax FROM events"
                " WHERE start_utc>=? ORDER BY start_utc", (t0,)).fetchall()
            night_counts = {}
        finally:
            con.close()
        # per-day aggregates + day x hour on-time matrix (local time)
        daily: dict[str, dict] = {}
        matrix: dict[str, list[float]] = {}
        for ev in events:
            lt = time.localtime(ev["start_utc"])
            d = time.strftime("%Y-%m-%d", lt)
            daily.setdefault(d, {"events": 0, "on_time_s": 0.0,
                                 "max_lafmax": None,
                                 "night_events_55": 0})
            matrix.setdefault(d, [0.0] * 24)
            dur = ev["end_utc"] - ev["start_utc"]
            daily[d]["events"] += 1
            daily[d]["on_time_s"] += dur
            m = daily[d]["max_lafmax"]
            daily[d]["max_lafmax"] = ev["lafmax"] if m is None \
                else max(m, ev["lafmax"])
            # night (23:00-07:00) WHO-style count
            if (lt.tm_hour >= 23 or lt.tm_hour < 7) and ev["lafmax"] >= 55.0:
                daily[d]["night_events_55"] += 1
            matrix[d][lt.tm_hour] += dur
        return {"days": days, "daily": daily, "hour_matrix": matrix}

    def events(self, days: int) -> list[dict]:
        t0 = time.time() - days * 86400
        con = self._db()
        try:
            rows = [dict(r) for r in con.execute(
                "SELECT * FROM events WHERE start_utc>=?"
                " ORDER BY start_utc DESC", (t0,))]
            self._attach_tags(con, rows)
        finally:
            con.close()
        for e in rows:
            e["has_clip"] = bool(e["clip_path"]) and not e["redacted"]
            e.pop("clip_path", None)
        return rows

    def clip_path(self, event_id: int) -> str | None:
        con = self._db()
        try:
            row = con.execute(
                "SELECT clip_path, redacted FROM events WHERE id=?",
                (event_id,)).fetchone()
        finally:
            con.close()
        if not row or row["redacted"] or not row["clip_path"]:
            return None
        return row["clip_path"]

    def tags(self) -> list[dict]:
        con = self._db()
        try:
            return [
                {"id": r["id"], "name": r["name"], "uses": r["uses"]}
                for r in con.execute(
                    "SELECT t.id, t.name, COUNT(et.event_id) AS uses"
                    " FROM tags t LEFT JOIN event_tags et ON et.tag_id=t.id"
                    " GROUP BY t.id ORDER BY t.name")
            ]
        finally:
            con.close()

    # -- writes --------------------------------------------------------

    def create_tag(self, name: str):
        from .storage import Store

        def _do():
            store = Store(self.db_path)
            try:
                store.ensure_tag(name)
            finally:
                store.close()

        self._retry_locked(_do)

    def tag_event(self, event_id: int, add: str | None, remove: str | None):
        from .storage import Store

        def _do():
            store = Store(self.db_path)
            try:
                if add:
                    store.tag_event(event_id, add)
                if remove:
                    store.untag_event(event_id, remove)
            finally:
                store.close()

        self._retry_locked(_do)

    def redact(self, event_id: int):
        def _do():
            con = self._db_rw()
            try:
                row = con.execute("SELECT clip_path FROM events WHERE id=?",
                                  (event_id,)).fetchone()
                con.execute(
                    "UPDATE events SET redacted=1, clip_path=NULL,"
                    " clip_sha256=NULL WHERE id=?", (event_id,))
                con.commit()
                return row
            finally:
                con.close()

        row = self._retry_locked(_do)
        if row and row["clip_path"]:
            Path(row["clip_path"]).unlink(missing_ok=True)

    def add_diary(self, text: str, ts: float | None):
        def _do():
            con = self._db_rw()
            try:
                now = time.time()
                con.execute(
                    "INSERT INTO diary (ts_utc, created_utc, text)"
                    " VALUES (?,?,?)",
                    (ts if ts else now, now, text))
                con.commit()
            finally:
                con.close()

        self._retry_locked(_do)


class Handler(BaseHTTPRequestHandler):
    api: Api = None  # set by serve()

    def log_message(self, fmt, *args):
        log.debug(fmt, *args)

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(url.query)
        try:
            if url.path == "/":
                html = (STATIC_DIR / "index.html").read_bytes()
                self._send(200, html, "text/html; charset=utf-8")
            elif url.path in ("/m", "/m/", "/mobile"):
                html = (STATIC_DIR / "mobile.html").read_bytes()
                self._send(200, html, "text/html; charset=utf-8")
            elif url.path == "/api/presets":
                self._json(self.api.cfg.get("diary_presets",
                                            DEFAULT_PRESETS))
            elif url.path == "/api/live":
                self._json(self.api.live())
            elif url.path == "/api/status":
                self._json(self.api.status())
            elif url.path == "/api/day":
                self._json(self.api.day(q.get("date", [None])[0]))
            elif url.path == "/api/history":
                self._json(self.api.history(int(q.get("days", ["28"])[0])))
            elif url.path == "/api/events":
                self._json(self.api.events(int(q.get("days", ["7"])[0])))
            elif url.path == "/api/tags":
                self._json(self.api.tags())
            elif url.path.startswith("/clip/"):
                self._serve_clip(int(url.path.split("/")[2]))
            else:
                self._json({"error": "not found"}, 404)
        except Exception as e:  # noqa: BLE001
            log.exception("GET %s failed", self.path)
            self._json({"error": str(e)}, 500)

    def _serve_clip(self, event_id: int):
        path = self.api.clip_path(event_id)
        if not path or not Path(path).exists():
            self._json({"error": "no clip"}, 404)
            return
        p = Path(path)
        ctype = "audio/flac" if p.suffix == ".flac" else "audio/wav"
        self._send(200, p.read_bytes(), ctype)

    def do_POST(self):
        url = urllib.parse.urlparse(self.path)
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        try:
            parts = url.path.strip("/").split("/")
            if url.path == "/api/diary":
                text = (body.get("text") or "").strip()
                if not text:
                    self._json({"error": "empty"}, 400)
                    return
                self.api.add_diary(text, body.get("ts"))
                self._json({"ok": True})
            elif url.path == "/api/tags":
                name = (body.get("name") or "").strip()
                if not name:
                    self._json({"error": "empty tag name"}, 400)
                    return
                self.api.create_tag(name)
                self._json({"ok": True})
            elif (len(parts) == 4 and parts[0] == "api"
                  and parts[1] == "event"):
                eid = int(parts[2])
                if parts[3] == "tags":
                    add = (body.get("add") or "").strip() or None
                    remove = (body.get("remove") or "").strip() or None
                    if not add and not remove:
                        self._json({"error": "nothing to do"}, 400)
                        return
                    self.api.tag_event(eid, add, remove)
                    self._json({"ok": True})
                elif parts[3] == "redact":
                    self.api.redact(eid)
                    self._json({"ok": True})
                else:
                    self._json({"error": "bad action"}, 404)
            else:
                self._json({"error": "not found"}, 404)
        except Exception as e:  # noqa: BLE001
            log.exception("POST %s failed", self.path)
            self._json({"error": str(e)}, 500)


def serve(db_path: str, live_file: str, cfg: dict,
          host: str = "127.0.0.1", port: int = 8321) -> ThreadingHTTPServer:
    Handler.api = Api(db_path, live_file, cfg)
    httpd = ThreadingHTTPServer((host, port), Handler)
    log.info("dashboard on http://%s:%d", host, port)
    return httpd
