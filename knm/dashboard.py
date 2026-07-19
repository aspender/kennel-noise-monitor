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
import random
import shutil
import sqlite3
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from .util import exclude_tags_from_cfg, own_dog_tag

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
        # events recently served to labellers (avoids two family members
        # getting the same clip); event_id -> served_at
        self._serving: dict[int, float] = {}
        self._serving_lock = threading.Lock()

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

    def _exclusion_sql(self, alias: str = "events") -> tuple[str, list]:
        """SQL fragment excluding analysis-excluded events (own dog etc.)."""
        excl = sorted(exclude_tags_from_cfg(self.cfg))
        if not excl:
            return "", []
        ph = ",".join("?" * len(excl))
        return (f" AND {alias}.id NOT IN (SELECT et.event_id"
                f" FROM event_tags et JOIN tags t ON t.id=et.tag_id"
                f" WHERE t.name IN ({ph}))", excl)

    def own_dog_threshold(self, con) -> tuple[str | None, float | None]:
        """(tag, LAFmax threshold) above which loud events are suggested as
        possibly the household dog. Manual config wins; otherwise derived
        as the 10th percentile of already-tagged own-dog events (needs 5+);
        fallback 70 dB."""
        tag = own_dog_tag(self.cfg)
        if not tag:
            return None, None
        manual = (self.cfg.get("own_dog") or {}).get("suggest_lafmax_db")
        if manual:
            return tag, float(manual)
        vals = [r[0] for r in con.execute(
            "SELECT e.lafmax FROM events e"
            " JOIN event_tags et ON et.event_id=e.id"
            " JOIN tags t ON t.id=et.tag_id WHERE t.name=?", (tag,))]
        if len(vals) >= 5:
            return tag, round(float(np.percentile(vals, 10)), 1)
        return tag, 70.0

    def own_dog_suggestions(self, days: float, limit: int = 20) -> dict:
        con = self._db()
        try:
            tag, thr = self.own_dog_threshold(con)
            if tag is None:
                return {"tag": None}
            t0 = time.time() - days * 86400
            rows = [dict(r) for r in con.execute(
                "SELECT * FROM events e WHERE e.start_utc>=? AND e.redacted=0"
                " AND e.lafmax>=?"
                " AND e.id NOT IN (SELECT et.event_id FROM event_tags et"
                "   JOIN tags t ON t.id=et.tag_id WHERE t.name=?)"
                " ORDER BY e.lafmax DESC LIMIT ?",
                (t0, thr, tag, int(limit)))]
            total = con.execute(
                "SELECT COUNT(*) FROM events e WHERE e.start_utc>=?"
                " AND e.redacted=0 AND e.lafmax>=?"
                " AND e.id NOT IN (SELECT et.event_id FROM event_tags et"
                "   JOIN tags t ON t.id=et.tag_id WHERE t.name=?)",
                (t0, thr, tag)).fetchone()[0]
            self._attach_tags(con, rows)
        finally:
            con.close()
        for e in rows:
            e["has_clip"] = bool(e["clip_path"]) and not e["redacted"]
            e.pop("clip_path", None)
        return {"tag": tag, "threshold": thr, "total": total, "events": rows}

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
            ex_sql, ex_args = self._exclusion_sql("events")
            events = [dict(r) for r in con.execute(
                "SELECT * FROM events WHERE start_utc>=? AND start_utc<?"
                + ex_sql + " ORDER BY start_utc", [t0, t1] + ex_args)]
            diary = [dict(r) for r in con.execute(
                "SELECT * FROM diary WHERE ts_utc>=? AND ts_utc<?"
                " ORDER BY ts_utc", (t0, t1))]
            weather = [dict(r) for r in con.execute(
                "SELECT * FROM weather WHERE ts_utc>=? AND ts_utc<?"
                " ORDER BY ts_utc", (t0, t1))]
        finally:
            con.close()
        on_time = sum(e["end_utc"] - e["start_utc"] for e in events)
        n_events = len(events)
        # keep the day payload light: chart only needs time + level, and
        # with very busy days only the loudest markers are useful anyway
        events.sort(key=lambda e: e["lafmax"], reverse=True)
        slim = [{"id": e["id"], "start_utc": e["start_utc"],
                 "lafmax": e["lafmax"]} for e in events[:500]]
        slim.sort(key=lambda e: e["start_utc"])
        return {"date": date_str, "intervals": intervals, "events": slim,
                "n_events": n_events, "diary": diary, "weather": weather,
                "on_time_s": round(on_time, 1)}

    def history(self, days: int) -> dict:
        now = time.time()
        t0 = day_bounds(time.strftime("%Y-%m-%d",
                        time.localtime(now - (days - 1) * 86400)))[0]
        con = self._db()
        try:
            ex_sql, ex_args = self._exclusion_sql("events")
            events = con.execute(
                "SELECT start_utc, end_utc, lafmax FROM events"
                " WHERE start_utc>=?" + ex_sql + " ORDER BY start_utc",
                [t0] + ex_args).fetchall()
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

    def events(self, days: float, limit: int = 50, offset: int = 0,
               min_lafmax: float | None = None, tag: str | None = None,
               untagged: bool = False, sort: str = "time",
               order: str = "desc") -> dict:
        """Paged, filtered event query. Returns {total, events} so the UI
        never has to hold more than one page in the DOM."""
        t0 = time.time() - days * 86400
        where = ["start_utc>=?"]
        args: list = [t0]
        if min_lafmax is not None:
            where.append("lafmax>=?")
            args.append(min_lafmax)
        if tag:
            where.append(
                "id IN (SELECT et.event_id FROM event_tags et"
                " JOIN tags t ON t.id=et.tag_id WHERE t.name=?)")
            args.append(tag.strip().lower())
        if untagged:
            where.append("id NOT IN (SELECT event_id FROM event_tags)")
        w = " AND ".join(where)
        col = {"time": "start_utc", "lafmax": "lafmax",
               "duration": "(end_utc-start_utc)",
               "score": "bark_score"}.get(sort, "start_utc")
        direction = "ASC" if order == "asc" else "DESC"
        limit = max(1, min(int(limit), 500))
        offset = max(0, int(offset))
        con = self._db()
        try:
            total = con.execute(
                f"SELECT COUNT(*) FROM events WHERE {w}", args).fetchone()[0]
            rows = [dict(r) for r in con.execute(
                f"SELECT * FROM events WHERE {w}"
                f" ORDER BY {col} {direction}, id DESC LIMIT ? OFFSET ?",
                args + [limit, offset])]
            self._attach_tags(con, rows)
        finally:
            con.close()
        for e in rows:
            e["has_clip"] = bool(e["clip_path"]) and not e["redacted"]
            e.pop("clip_path", None)
        return {"total": total, "offset": offset, "limit": limit,
                "events": rows}

    # -- labelling game --------------------------------------------------

    SERVING_TTL_S = 300

    def _label_counts(self, con) -> dict:
        total = con.execute(
            "SELECT COUNT(*) FROM events WHERE clip_path IS NOT NULL"
            " AND redacted=0").fetchone()[0]
        labelled = con.execute(
            "SELECT COUNT(*) FROM events WHERE clip_path IS NOT NULL"
            " AND redacted=0 AND id IN (SELECT event_id FROM event_tags)"
        ).fetchone()[0]
        return {"total": total, "labelled": labelled,
                "remaining": total - labelled}

    def label_next(self, skip_id: int | None = None) -> dict:
        """Pick the next clip to label.

        Selection (active learning rather than pure random):
          ~50%  most uncertain by classifier (bark_score nearest 0.5) —
                these labels teach us the most about the right threshold;
          ~25%  loudest unlabelled — the events that matter most as evidence;
          ~25%  pure random — keeps coverage honest and un-biased.
        Recently served events are excluded for 5 minutes so several people
        can label in parallel without collisions.
        """
        con = self._db()
        try:
            counts = self._label_counts(con)
            rows = con.execute(
                "SELECT id, lafmax, bark_score FROM events"
                " WHERE clip_path IS NOT NULL AND redacted=0"
                " AND id NOT IN (SELECT event_id FROM event_tags)"
            ).fetchall()
        finally:
            con.close()
        now = time.time()
        with self._serving_lock:
            self._serving = {k: v for k, v in self._serving.items()
                             if now - v < self.SERVING_TTL_S}
            pool = [r for r in rows if r["id"] not in self._serving
                    and r["id"] != skip_id]
            if not pool:
                pool = [r for r in rows if r["id"] != skip_id]  # near the end
            if not pool:
                return {"done": True, **counts}
            r = random.random()
            scored = [x for x in pool if x["bark_score"] is not None]
            if r < 0.5 and scored:
                scored.sort(key=lambda x: abs(x["bark_score"] - 0.5))
                pick = random.choice(scored[:20])
            elif r < 0.75:
                loud = sorted(pool, key=lambda x: x["lafmax"], reverse=True)
                pick = random.choice(loud[:20])
            else:
                pick = random.choice(pool)
            self._serving[pick["id"]] = now
        con = self._db()
        try:
            ev = dict(con.execute("SELECT * FROM events WHERE id=?",
                                  (pick["id"],)).fetchone())
            od_tag, od_thr = self.own_dog_threshold(con)
        finally:
            con.close()
        ev.pop("clip_path", None)
        ev.pop("label", None)
        out = {"event": ev, **counts}
        if od_tag and od_thr is not None and ev["lafmax"] >= od_thr:
            out["own_dog_hint"] = od_tag
        return out

    def label_apply(self, event_id: int, tag: str) -> dict:
        self.tag_event(event_id, tag, None)
        with self._serving_lock:
            self._serving.pop(event_id, None)
        con = self._db()
        try:
            return self._label_counts(con)
        finally:
            con.close()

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
            elif url.path in ("/label", "/label/"):
                html = (STATIC_DIR / "label.html").read_bytes()
                self._send(200, html, "text/html; charset=utf-8")
            elif url.path == "/api/label/next":
                skip = q.get("skip", [None])[0]
                self._json(self.api.label_next(
                    int(skip) if skip else None))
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
                mlx = q.get("min_lafmax", [None])[0]
                self._json(self.api.events(
                    days=float(q.get("days", ["7"])[0]),
                    limit=int(q.get("limit", ["50"])[0]),
                    offset=int(q.get("offset", ["0"])[0]),
                    min_lafmax=float(mlx) if mlx else None,
                    tag=q.get("tag", [None])[0],
                    untagged=q.get("untagged", ["0"])[0] == "1",
                    sort=q.get("sort", ["time"])[0],
                    order=q.get("order", ["desc"])[0],
                ))
            elif url.path == "/api/tags":
                self._json(self.api.tags())
            elif url.path == "/api/owndog/suggestions":
                self._json(self.api.own_dog_suggestions(
                    days=float(q.get("days", ["7"])[0]),
                    limit=int(q.get("limit", ["20"])[0])))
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
            elif url.path == "/api/label":
                eid = body.get("event_id")
                tag = (body.get("tag") or "").strip()
                if not eid or not tag:
                    self._json({"error": "event_id and tag required"}, 400)
                    return
                self._json(self.api.label_apply(int(eid), tag))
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
