"""Phase 3 tests: dashboard API over real HTTP against a seeded store."""

import json
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

from knm import audioio
from knm.dashboard import serve
from knm.storage import Store


def seed_store(tmp_path: Path) -> tuple[str, str, int]:
    db = tmp_path / "d.sqlite"
    store = Store(db)
    sid = store.start_session("garden", mic_height_m=1.4)
    store.add_calibration(94.0, -30.0, sid, kind="initial")
    now = time.time()
    day = time.mktime(time.strptime(time.strftime("%Y-%m-%d"), "%Y-%m-%d"))
    # intervals across today
    for k in range(4):
        store.write_interval({
            "ts_utc": day + 8 * 3600 + k * 900, "session_id": sid,
            "laeq": 42.0 + k, "lafmax": 60.0 + k, "la90": 33.0, "la50": 38.0,
            "la10": 45.0, "n_seconds": 900, "complete": 1,
            "cal_offset_db": 124.0,
        })
    # seconds (for capture_alive)
    class M:
        laeq, lafmax, lafmin, lcpeak = 40.0, 55.0, 30.0, 70.0
    store.write_second(now - 5, sid, M)

    class Ev:
        start_ts = day + 9 * 3600
        end_ts = day + 9 * 3600 + 12
        n_seconds = 12
        lafmax, laeq, background_db = 62.0, 55.0, 33.0

    eid = store.write_event(sid, Ev)
    clip = tmp_path / "clip.wav"
    w = audioio.AudioWriter(clip, 8000)
    w.write(np.zeros(4000))
    w.close()
    store.attach_clip([eid], str(clip), Ev.start_ts - 2,
                      audioio.sha256_file(clip))

    class Ev2:  # night event, LAFmax >= 55
        start_ts = day + 1 * 3600
        end_ts = day + 1 * 3600 + 5
        n_seconds = 5
        lafmax, laeq, background_db = 58.0, 50.0, 25.0

    store.write_event(sid, Ev2)
    store.add_diary("test diary entry", day + 10 * 3600)
    store.write_weather({"ts_utc": now, "temperature_c": 12.0, "wind_ms": 2.0,
                         "wind_dir_deg": 180, "precip_mm": 0.0, "excluded": 0})
    store.commit()
    store.close()

    live = tmp_path / "live.json"
    live.write_text(json.dumps({"ok": True, "ts": time.time(), "laeq": 41.2,
                                "lafmax": 52.0, "background": 33.0,
                                "event_active": False,
                                "recording_clip": False}))
    return str(db), str(live), eid


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=10) as r:
        return json.loads(r.read()), r.status, r.headers.get("Content-Type")


def post(base, path, obj):
    req = urllib.request.Request(
        base + path, data=json.dumps(obj).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read()), r.status


def test_dashboard_api(tmp_path):
    db, live, eid = seed_store(tmp_path)
    httpd = serve(db, live, {}, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # UI page
        with urllib.request.urlopen(base + "/", timeout=10) as r:
            html = r.read().decode()
        assert "Kennel Noise Monitor" in html

        d, code, _ = get(base, "/api/live")
        assert code == 200 and d["ok"] and d["laeq"] == 41.2

        s, _, _ = get(base, "/api/status")
        assert s["capture_alive"] is True
        assert s["session"]["position_id"] == "garden"
        assert abs(s["calibration"]["offset_db"] - 124.0) < 1e-9
        assert s["weather"]["wind_ms"] == 2.0

        day, _, _ = get(base, "/api/day")
        assert len(day["intervals"]) == 4
        assert day["n_events"] == 2
        assert day["on_time_s"] == 17.0
        assert day["diary"][0]["text"] == "test diary entry"
        # day events are slim (chart payload): id/start/lafmax only
        ev = [e for e in day["events"] if e["id"] == eid][0]
        assert set(ev.keys()) == {"id", "start_utc", "lafmax"}

        # full event data via the paged endpoint
        d0, _, _ = get(base, "/api/events?days=7")
        assert d0["total"] == 2
        full = [e for e in d0["events"] if e["id"] == eid][0]
        assert full["has_clip"] is True
        assert "clip_path" not in full  # path never exposed to the browser

        h, _, _ = get(base, "/api/history?days=7")
        today = time.strftime("%Y-%m-%d")
        assert h["daily"][today]["events"] == 2
        assert h["daily"][today]["night_events_55"] == 1
        assert h["hour_matrix"][today][9] == 12.0

        # clip serving
        with urllib.request.urlopen(f"{base}/clip/{eid}", timeout=10) as r:
            assert r.status == 200
            assert r.headers["Content-Type"].startswith("audio/")
            assert len(r.read()) > 1000

        # tags: defaults listed
        tags, _, _ = get(base, "/api/tags")
        names = [t["name"] for t in tags]
        assert "bark" in names and "person" in names

        # add existing tag, then a brand-new one (created on the fly)
        r, code = post(base, f"/api/event/{eid}/tags", {"add": "bark"})
        assert code == 200
        post(base, f"/api/event/{eid}/tags", {"add": "Lawnmower"})
        d1, _, _ = get(base, "/api/events?days=7")
        e = [x for x in d1["events"] if x["id"] == eid][0]
        assert e["tags"] == ["bark", "lawnmower"]  # normalised lowercase
        assert "label" not in e
        tags, _, _ = get(base, "/api/tags")
        lm = [t for t in tags if t["name"] == "lawnmower"][0]
        assert lm["uses"] == 1

        # remove a tag
        post(base, f"/api/event/{eid}/tags", {"remove": "bark"})
        d2, _, _ = get(base, "/api/events?days=7")
        assert [x for x in d2["events"] if x["id"] == eid][0]["tags"] == ["lawnmower"]

        # create tag directly
        post(base, "/api/tags", {"name": "delivery van"})
        tags, _, _ = get(base, "/api/tags")
        assert "delivery van" in [t["name"] for t in tags]

        # tag filter on the paged endpoint
        dtf, _, _ = get(base, "/api/events?days=7&tag=lawnmower")
        assert dtf["total"] == 1 and dtf["events"][0]["id"] == eid

        # retrospective diary entry via ts
        past = time.time() - 3 * 3600
        post(base, "/api/diary", {"text": "retro note", "ts": past})
        day3, _, _ = get(base, "/api/day")
        retro = [x for x in day3["diary"] if x["text"] == "retro note"]
        assert retro and abs(retro[0]["ts_utc"] - past) < 1
        assert retro[0]["created_utc"] > past + 3000  # entry time preserved

        # diary via API
        post(base, "/api/diary", {"text": "from dashboard"})
        day2, _, _ = get(base, "/api/day")
        assert any(x["text"] == "from dashboard" for x in day2["diary"])

        # redact deletes the clip and hides it
        post(base, f"/api/event/{eid}/redact", {})
        dr, _, _ = get(base, "/api/events?days=7")
        e = [x for x in dr["events"] if x["id"] == eid][0]
        assert e["redacted"] == 1 and e["has_clip"] is False
        assert not Path(tmp_path / "clip.wav").exists()
        try:
            urllib.request.urlopen(f"{base}/clip/{eid}", timeout=10)
            raised = False
        except urllib.error.HTTPError as ex:
            raised = ex.code == 404
        assert raised
    finally:
        httpd.shutdown()


def test_events_pagination_and_filters(tmp_path):
    """1500+ events must never reach the browser in one response."""
    db = tmp_path / "p.sqlite"
    store = Store(db)
    sid = store.start_session("garden")
    now = time.time()
    n = 130
    ids = []
    for i in range(n):
        class Ev:
            start_ts = now - 3600 - i * 20
            end_ts = start_ts + 5
            n_seconds = 5
            lafmax = 45.0 + (i % 40)
            laeq, background_db = 40.0, 30.0
        ids.append(store.write_event(sid, Ev))
    store.tag_event(ids[0], "bark")
    store.commit()
    store.close()
    live = tmp_path / "live.json"
    live.write_text(json.dumps({"ok": True, "ts": time.time(), "laeq": 40.0,
                                "lafmax": 50.0, "background": 30.0,
                                "event_active": False,
                                "recording_clip": False}))
    httpd = serve(str(db), str(live), {}, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        # default page: 50 rows, total reported
        d, _, _ = get(base, "/api/events?days=7")
        assert d["total"] == n and len(d["events"]) == 50
        # paging: no overlap, correct remainder on the last page
        d2, _, _ = get(base, "/api/events?days=7&offset=100")
        assert len(d2["events"]) == 30
        ids_p1 = {e["id"] for e in d["events"]}
        ids_p3 = {e["id"] for e in d2["events"]}
        assert not ids_p1 & ids_p3
        # limit is capped server-side
        d3, _, _ = get(base, "/api/events?days=7&limit=100000")
        assert len(d3["events"]) <= 500
        # min_lafmax filter
        d4, _, _ = get(base, "/api/events?days=7&min_lafmax=80")
        assert d4["total"] == sum(1 for i in range(n) if 45 + (i % 40) >= 80)
        # untagged filter
        d5, _, _ = get(base, "/api/events?days=7&untagged=1")
        assert d5["total"] == n - 1
        # sort by loudest
        d6, _, _ = get(base, "/api/events?days=7&sort=lafmax&order=desc")
        laf = [e["lafmax"] for e in d6["events"]]
        assert laf == sorted(laf, reverse=True)
    finally:
        httpd.shutdown()


def test_labelling_game(tmp_path):
    import numpy as np

    from knm import audioio

    db = tmp_path / "l.sqlite"
    store = Store(db)
    sid = store.start_session("garden")
    now = time.time()
    ids = []
    for i in range(4):
        class Ev:
            start_ts = now - 3600 - i * 100
            end_ts = start_ts + 4
            n_seconds = 4
            lafmax = 50.0 + i
            laeq, background_db = 45.0, 30.0
        eid = store.write_event(sid, Ev)
        clip = tmp_path / f"c{i}.wav"
        w = audioio.AudioWriter(clip, 8000)
        w.write(np.zeros(2000))
        w.close()
        store.attach_clip([eid], str(clip), Ev.start_ts,
                          audioio.sha256_file(clip))
        if i % 2 == 0:
            store.set_bark_score(eid, 0.4 + 0.1 * i)
        ids.append(eid)
    # one pre-labelled event (must never be served)
    store.tag_event(ids[3], "vehicle")
    store.commit()
    store.close()
    live = tmp_path / "live.json"
    live.write_text(json.dumps({"ok": True, "ts": time.time(), "laeq": 40.0,
                                "lafmax": 50.0, "background": 30.0,
                                "event_active": False,
                                "recording_clip": False}))
    httpd = serve(str(db), str(live), {}, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(base + "/label", timeout=10) as r:
            assert "What" in r.read().decode()

        d, _, _ = get(base, "/api/label/next")
        assert d["total"] == 4 and d["labelled"] == 1 and d["remaining"] == 3
        assert d["event"]["id"] in ids[:3]  # never the pre-labelled one
        assert "clip_path" not in d["event"]
        first = d["event"]["id"]

        # a second concurrent labeller gets a different clip (serving TTL)
        d2, _, _ = get(base, "/api/label/next")
        assert d2["event"]["id"] != first

        # label everything
        served = {first, d2["event"]["id"]}
        counts, code = post(base, "/api/label",
                            {"event_id": first, "tag": "bark"})
        assert code == 200 and counts["labelled"] == 2
        post(base, "/api/label", {"event_id": d2["event"]["id"], "tag": "other"})
        d3, _, _ = get(base, "/api/label/next")
        last = d3["event"]["id"]
        assert last not in served and last in ids[:3]
        post(base, "/api/label", {"event_id": last, "tag": "bark"})

        d4, _, _ = get(base, "/api/label/next")
        assert d4.get("done") is True and d4["remaining"] == 0

        # labels landed as ordinary tags
        con = __import__("sqlite3").connect(db)
        n_bark = con.execute(
            "SELECT COUNT(*) FROM event_tags et JOIN tags t ON t.id=et.tag_id"
            " WHERE t.name='bark'").fetchone()[0]
        con.close()
        assert n_bark == 2
    finally:
        httpd.shutdown()


def test_mobile_page_and_presets(tmp_path):
    db, live, _ = seed_store(tmp_path)
    httpd = serve(db, live, {"diary_presets": ["Very loud", "Woken up",
                                               "Too early", "Too late"]},
                  host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(base + "/m", timeout=10) as r:
            html = r.read().decode()
        assert "Quick diary note" in html
        p, code, _ = get(base, "/api/presets")
        assert code == 200 and p == ["Very loud", "Woken up",
                                     "Too early", "Too late"]
        # pressing a preset = plain diary POST with current time
        post(base, "/api/diary", {"text": "Woken up"})
        day, _, _ = get(base, "/api/day")
        assert any(x["text"] == "Woken up" for x in day["diary"])
    finally:
        httpd.shutdown()


def test_tag_storage_and_label_migration(tmp_path):
    db = tmp_path / "m.sqlite"
    store = Store(db)
    sid = store.start_session("p")

    class Ev:
        start_ts, end_ts, n_seconds = 100.0, 103.0, 3
        lafmax, laeq, background_db = 60.0, 55.0, 30.0

    eid = store.write_event(sid, Ev)
    # simulate a legacy label written by the old code
    store.db.execute("UPDATE events SET label='Bark' WHERE id=?", (eid,))
    store.commit()
    store.close()
    # reopening migrates the label into a tag
    store = Store(db)
    assert store.event_tags(eid) == ["bark"]
    assert store.db.execute(
        "SELECT label FROM events WHERE id=?", (eid,)).fetchone()[0] is None
    # tag ops
    store.tag_event(eid, "person")
    store.tag_event(eid, "person")  # idempotent
    assert store.event_tags(eid) == ["bark", "person"]
    store.untag_event(eid, "bark")
    assert store.event_tags(eid) == ["person"]
    uses = {t["name"]: t["uses"] for t in store.list_tags()}
    assert uses["person"] == 1 and uses["bark"] == 0
    store.close()


def test_diary_write_survives_logger_write_lock(tmp_path):
    """Regression: a diary POST while the logger holds an open write
    transaction must wait and succeed, not fail 'database is locked'."""
    import sqlite3

    from knm.dashboard import Api

    db, live, _ = seed_store(tmp_path)
    api = Api(db, live, {})

    # simulate the logger holding a write transaction for ~2 s
    holder = sqlite3.connect(db, timeout=15.0, check_same_thread=False)
    holder.execute("PRAGMA busy_timeout=15000")
    holder.execute("BEGIN IMMEDIATE")
    holder.execute(
        "INSERT INTO events_log (ts_utc, kind, detail) VALUES (?,?,?)",
        (time.time(), "test", "lock-holder"))

    def release_later():
        time.sleep(2.0)
        holder.commit()
        holder.close()

    t = threading.Thread(target=release_later)
    t.start()
    start = time.time()
    api.add_diary("logged during lock", None)  # must block then succeed
    elapsed = time.time() - start
    t.join()
    assert elapsed < 14.0
    con = sqlite3.connect(db)
    n = con.execute("SELECT COUNT(*) FROM diary WHERE text=?",
                    ("logged during lock",)).fetchone()[0]
    con.close()
    assert n == 1


def test_dashboard_live_stale(tmp_path):
    db, live, _ = seed_store(tmp_path)
    Path(live).unlink()
    httpd = serve(db, live, {}, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        d, code, _ = get(f"http://127.0.0.1:{port}", "/api/live")
        assert code == 200 and d["ok"] is False
    finally:
        httpd.shutdown()
