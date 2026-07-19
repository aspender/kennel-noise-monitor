"""Own-dog (Luna) suggestion and analysis-exclusion tests."""

import json
import threading
import time
import urllib.request

import numpy as np

from knm import report, tune
from knm.dashboard import serve
from knm.storage import Store
from knm.util import exclude_tags_from_cfg, own_dog_tag

CFG = {"own_dog": {"tag": "luna", "suggest_lafmax_db": None}}


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=10) as r:
        return json.loads(r.read()), r.status


def mk_event(store, sid, ts, dur, lafmax, laeq=50.0, tag=None):
    class Ev:
        start_ts, end_ts, n_seconds = ts, ts + dur, int(dur)
        pass
    Ev.lafmax, Ev.laeq, Ev.background_db = lafmax, laeq, 30.0
    eid = store.write_event(sid, Ev)
    if tag:
        store.tag_event(eid, tag)
    return eid


def test_util_exclude_tags():
    assert own_dog_tag(CFG) == "luna"
    assert exclude_tags_from_cfg(CFG) == {"luna"}
    assert exclude_tags_from_cfg(
        {"own_dog": {"tag": "Luna"}, "exclude_tags": ["Next-Door"]}
    ) == {"luna", "next-door"}
    assert exclude_tags_from_cfg({}) == set()


def seed_common(store, sid):
    now = time.time()
    ids = {}
    # 6 luna-tagged events, loud (75-85 dB) -> auto threshold ~75.5
    for i in range(6):
        ids[f"luna{i}"] = mk_event(store, sid, now - 4000 - i * 60, 8,
                                   75.0 + 2 * i, laeq=70.0, tag="luna")
    # kennels barks, modest levels
    ids["bark1"] = mk_event(store, sid, now - 3000, 20, 55.0, tag="bark")
    ids["bark2"] = mk_event(store, sid, now - 2900, 10, 58.0, tag="bark")
    # untagged loud event (Luna candidate) and untagged quiet event
    ids["loud_untagged"] = mk_event(store, sid, now - 2000, 6, 80.0)
    ids["quiet_untagged"] = mk_event(store, sid, now - 1900, 6, 52.0)
    store.commit()
    return ids


def test_suggestions_api_and_threshold(tmp_path):
    db = tmp_path / "o.sqlite"
    store = Store(db)
    sid = store.start_session("garden")
    ids = seed_common(store, sid)
    store.close()
    live = tmp_path / "live.json"
    live.write_text(json.dumps({"ok": True, "ts": time.time(), "laeq": 40,
                                "lafmax": 50, "background": 30,
                                "event_active": False,
                                "recording_clip": False}))
    httpd = serve(str(db), str(live), CFG, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        d, code = get(base, "/api/owndog/suggestions?days=7")
        assert code == 200 and d["tag"] == "luna"
        # auto threshold = 10th pct of [75,77,79,81,83,85] ~= 76
        assert 74.0 <= d["threshold"] <= 78.0
        sug_ids = [e["id"] for e in d["events"]]
        assert ids["loud_untagged"] in sug_ids       # loud + untagged
        assert ids["quiet_untagged"] not in sug_ids  # too quiet
        for k in [f"luna{i}" for i in range(6)]:
            assert ids[k] not in sug_ids             # already tagged

        # day aggregates exclude luna events
        day, _ = get(base, "/api/day")
        day_ids = [e["id"] for e in day["events"]]
        for i in range(6):
            assert ids[f"luna{i}"] not in day_ids
        assert ids["bark1"] in day_ids

        # history heatmap excludes them too: total on-time = barks (30s)
        # + untagged (12s) = 42s
        h, _ = get(base, "/api/history?days=2")
        total = sum(sum(v) for v in h["hour_matrix"].values())
        assert abs(total - 42.0) < 0.01
    finally:
        httpd.shutdown()


def test_manual_threshold_override(tmp_path):
    db = tmp_path / "m.sqlite"
    store = Store(db)
    sid = store.start_session("p")
    seed_common(store, sid)
    store.close()
    live = tmp_path / "live.json"
    live.write_text("{}")
    cfg = {"own_dog": {"tag": "luna", "suggest_lafmax_db": 79.5}}
    httpd = serve(str(db), str(live), cfg, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        d, _ = get(f"http://127.0.0.1:{port}", "/api/owndog/suggestions?days=7")
        assert d["threshold"] == 79.5
    finally:
        httpd.shutdown()


def test_report_excludes_luna(tmp_path):
    store = Store(tmp_path / "r.sqlite")
    sid = store.start_session("p")
    ids = seed_common(store, sid)
    t_from, t_to = time.time() - 86400, time.time()
    d = report.gather(store, t_from, t_to,
                      exclude_tags=exclude_tags_from_cfg(CFG))
    assert d["excluded_events"] == 6
    bark_ids = [e["id"] for e in d["top_events"]]
    for i in range(6):
        assert ids[f"luna{i}"] not in bark_ids
    # luna events out of daily bark counts & on-time
    total_barks = sum(s["barks"] for s in d["daily"].values())
    assert total_barks == d["barks_total"]
    assert ids["bark1"] in bark_ids
    html_text = report.render_html(d)
    assert "excluded from all kennel-noise figures" in html_text
    store.close()


def test_tune_sets_luna_aside(tmp_path):
    store = Store(tmp_path / "t.sqlite")
    sid = store.start_session("p")
    ids = seed_common(store, sid)
    # give scores so the classifier analysis runs
    for k, v in ids.items():
        store.set_bark_score(v, 0.9 if "luna" in k or "bark" in k else 0.2)
    store.tag_event(ids["quiet_untagged"], "vehicle")
    store.commit()
    res = tune.analyse(store, days=7,
                       exclude_tags=exclude_tags_from_cfg(CFG))
    c = res["counts"]
    assert c["excluded"] == 6
    assert c["labelled_positive"] == 2         # the two kennel barks
    assert c["labelled_negative"] == 1         # vehicle
    # luna's high scores must NOT appear among negatives (would poison AUC)
    assert res["classifier"]["auc"] == 1.0
    txt = tune.format_report(res)
    assert "6 excluded" in txt and "luna" in txt
    store.close()


def test_label_next_own_dog_hint(tmp_path):
    from knm.dashboard import Api

    db = tmp_path / "h.sqlite"
    store = Store(db)
    sid = store.start_session("p")
    now = time.time()
    for i in range(6):
        mk_event(store, sid, now - 5000 - i * 60, 8, 75.0 + 2 * i,
                 tag="luna")
    # single untagged loud event -> must come with a hint
    from knm import audioio
    eid = mk_event(store, sid, now - 100, 6, 82.0)
    clip = tmp_path / "c.wav"
    w = audioio.AudioWriter(clip, 8000)
    w.write(np.zeros(2000))
    w.close()
    store.attach_clip([eid], str(clip), now - 100, "x")
    store.commit()
    store.close()
    api = Api(str(db), str(tmp_path / "live.json"), CFG)
    d = api.label_next()
    assert d["event"]["id"] == eid
    assert d["own_dog_hint"] == "luna"
