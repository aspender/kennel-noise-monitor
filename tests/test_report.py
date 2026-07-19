"""Report generator tests against a seeded dataset with known answers."""

import time
from pathlib import Path

from knm import report
from knm.storage import Store


def _mk_ts(date_str, hh, mm=0):
    return time.mktime(time.strptime(f"{date_str} {hh:02d}:{mm:02d}",
                                     "%Y-%m-%d %H:%M"))


def seed(store, sid, day1, day2):
    # intervals: day period on day1 (4 valid), night on day1->day2 (2 valid,
    # 1 incomplete), one weather-excluded day interval
    def interval(ts, laeq, la90, complete=1):
        store.write_interval({
            "ts_utc": ts, "session_id": sid, "laeq": laeq, "lafmax": laeq + 15,
            "la90": la90, "la50": la90 + 3, "la10": laeq + 2,
            "n_seconds": 900 if complete else 300, "complete": complete,
            "cal_offset_db": 120.0})

    for k in range(4):  # 10:00-11:00 day1
        interval(_mk_ts(day1, 10) + k * 900, 45.0, 33.0)
    interval(_mk_ts(day1, 12), 50.0, 35.0)      # weather-excluded (see below)
    interval(_mk_ts(day1, 23, 30), 30.0, 21.0)  # night
    interval(_mk_ts(day2, 1), 30.0, 19.0)       # night
    interval(_mk_ts(day2, 2), 32.0, 20.0, complete=0)  # incomplete night

    store.write_weather({"ts_utc": _mk_ts(day1, 12, 10), "wind_ms": 8.0,
                         "precip_mm": 0.0, "temperature_c": 10,
                         "wind_dir_deg": 0, "excluded": 1})

    def event(ts, dur, lafmax, laeq, tag=None, score=None):
        class Ev:
            start_ts, end_ts, n_seconds = ts, ts + dur, int(dur)
            pass
        Ev.lafmax, Ev.laeq, Ev.background_db = lafmax, laeq, 30.0
        eid = store.write_event(sid, Ev)
        if tag:
            store.tag_event(eid, tag)
        if score is not None:
            store.set_bark_score(eid, score)
        return eid

    # day1 daytime: 3 tagged barks (60s total), 1 tagged vehicle,
    # 1 classifier bark, 1 classifier non-bark
    event(_mk_ts(day1, 10, 5), 20, 62.0, 55.0, tag="bark")
    event(_mk_ts(day1, 10, 20), 30, 58.0, 52.0, tag="bark")
    event(_mk_ts(day1, 10, 40), 10, 60.0, 54.0, tag="howl")
    event(_mk_ts(day1, 11, 0), 15, 57.0, 50.0, tag="vehicle")
    event(_mk_ts(day1, 11, 10), 12, 59.0, 51.0, score=0.8)
    event(_mk_ts(day1, 11, 20), 8, 56.0, 49.0, score=0.1)
    # night events: two loud barks (>=55, one >=60), one quiet
    event(_mk_ts(day1, 23, 40), 10, 57.0, 50.0, tag="bark")
    event(_mk_ts(day2, 1, 30), 12, 63.0, 55.0, tag="bark")
    event(_mk_ts(day2, 1, 45), 5, 45.0, 40.0, tag="bark")
    # loud night event whose PEAK is an aircraft (barking also present):
    # must not count toward the night >=55 criterion
    plane = event(_mk_ts(day2, 3, 0), 15, 66.0, 58.0, tag="bark")
    store.db.execute(
        "UPDATE events SET peak_class='aircraft', peak_class_score=0.8,"
        " class_scores='{\"dog\": 0.6, \"aircraft\": 0.8}' WHERE id=?",
        (plane,))
    store.tag_event(plane, "aircraft")

    store.add_diary("Woken up", _mk_ts(day2, 1, 32))
    store.add_diary("quiet spell", _mk_ts(day1, 15, 0))
    store.add_calibration(94.0, -30.0, sid, kind="initial")
    # backdate the session so it overlaps the (historical) report window
    store.db.execute("UPDATE sessions SET started_utc=? WHERE id=?",
                     (_mk_ts(day1, 0) - 100, sid))
    store.commit()


def test_gather_and_render(tmp_path):
    store = Store(tmp_path / "r.sqlite")
    sid = store.start_session("garden-boundary", description="bottom of garden",
                              mic_height_m=1.4)
    # two consecutive days, chosen mid-window
    day1 = time.strftime("%Y-%m-%d", time.localtime(time.time() - 3 * 86400))
    day2 = time.strftime("%Y-%m-%d", time.localtime(time.time() - 2 * 86400))
    seed(store, sid, day1, day2)

    t_from = _mk_ts(day1, 0)
    t_to = _mk_ts(day2, 23)
    d = report.gather(store, t_from, t_to, bark_threshold=0.4)

    assert d["events_total"] == 10
    # barks: 3 day-tagged + 1 classifier + 4 night-tagged = 8
    assert d["barks_total"] == 8
    assert d["bark_basis_counts"]["tagged"] == 7
    assert d["bark_basis_counts"]["classifier"] == 1

    s1 = d["daily"][day1]
    assert s1["barks"] == 5           # 4 daytime + 1 pre-midnight night bark
    assert s1["night_55"] == 1 and s1["night_60"] == 0
    s2 = d["daily"][day2]
    # the 66 dB aircraft-peak event is NOT counted despite containing barks
    assert s2["night_55"] == 1 and s2["night_60"] == 1
    assert s2["night_peak_other"] == 1

    day_p = d["periods"]["day"]
    assert day_p["valid_intervals"] == 4          # excluded + none incomplete
    assert abs(day_p["background_la90"] - 33.0) < 0.01
    assert day_p["bark_events"] == 4
    # on-time: 20+30+10+12 = 72 s over 4*900 s
    assert abs(day_p["on_time_s"] - 72.0) < 0.01
    assert abs(day_p["on_time_min_per_hr"] - 72 / 60) < 0.01
    # corrected level ~= bark_laeq + 10log10(72/3600)
    assert abs(day_p["on_time_corrected_level"]
               - (day_p["bark_laeq"] - 16.99)) < 0.05
    assert day_p["exceedance"] is not None

    night_p = d["periods"]["night"]
    assert night_p["valid_intervals"] == 2        # incomplete one dropped
    # 4 incl. the aircraft-peak event: barking is genuinely present, so it
    # still counts toward on-time/LAeq — only LAFmax claims are gated
    assert night_p["bark_events"] == 4
    assert abs(night_p["background_la90"] - 19.5) < 0.6

    # diary correlation: "Woken up" matches the 01:30 loud bark
    woken = [x for x in d["diary"] if x["text"] == "Woken up"][0]
    assert len(woken["matched_events"]) >= 1
    assert woken["matched_max_lafmax"] == 63.0
    quiet = [x for x in d["diary"] if x["text"] == "quiet spell"][0]
    assert quiet["matched_events"] == []

    # plain-language summary: seeded data has night barking well above
    # background and night events >=55 dB on both days -> strong
    s = d["summary"]
    assert s["level"] == "strong"
    assert "strongly indicate" in s["headline"]
    assert any("night" in r for r in s["reasons"])
    assert any("waking" in r for r in s["reasons"])
    # diary corroboration reason present ("Woken up" matched a night event)
    assert any("independently measured" in r for r in s["reasons"])
    # short period -> caveat
    assert any("days" in c for c in s["caveats"])

    # render + write
    out = report.generate(store, tmp_path / "report.html",
                          date_from=day1, date_to=day2)
    html_text = Path(out).read_text()
    assert "Kennel Noise Monitoring Report" in html_text
    assert "not an\nIEC 61672 Class 1" in html_text.replace(
        "not an IEC 61672 Class 1", "not an\nIEC 61672 Class 1")
    assert "Woken up" in html_text
    # peak attribution surfaced: appendix column + conservative-count note
    assert "Peak sound" in html_text
    assert "aircraft" in html_text
    assert "NOT counted" in html_text
    assert "Summary in plain language" in html_text
    assert "sum-strong" in html_text
    assert "not a formal" in html_text.replace("not a formal\n", "not a formal ")
    assert "<svg" in html_text
    # heat-map present: one cell per day-hour, with tooltips and legend
    assert "heat-map" in html_text
    n_days = len(d["daily"])
    assert html_text.count("<title>") >= n_days * 24
    assert "ProPG indicator" in html_text
    # the 10:00 hour on day1 had 60 s of barking -> a "1"-minute cell exists
    assert f"{day1} 10:00" in html_text
    assert "garden-boundary" in html_text
    assert day1 in html_text and day2 in html_text
    assert "ProPG" in html_text
    store.close()


def test_report_empty_period(tmp_path):
    store = Store(tmp_path / "e.sqlite")
    store.start_session("p")
    out = report.generate(store, tmp_path / "empty.html", days=1)
    text = Path(out).read_text()
    assert "Kennel Noise Monitoring Report" in text
    assert "No diary entries" in text
    assert "No significant kennel noise" in text  # minimal-level summary
    store.close()


def test_summary_levels():
    """Verdict scales sensibly with the data."""
    def base(periods=None, daily=None, barks=1):
        return {
            "t_from": 0.0, "t_to": 10 * 86400,
            "periods": periods or {
                p: {"exceedance": None, "on_time_min_per_hr": 0.5,
                    "target": report.PERIOD_TARGET[p]}
                for p in ("day", "evening", "night")},
            "daily": daily or {"2026-07-01": {"night_55": 0, "night_60": 0}},
            "diary": [], "barks_total": barks,
            "intervals_total": 100, "intervals_valid": 90,
            "bark_basis_counts": {"unclassified": 0},
        }

    quiet = report.summarise(base())
    assert quiet["level"] == "present"

    none = report.summarise(base(barks=0))
    assert none["level"] in ("minimal", "present")

    # daytime exceedance just above target with min penalty -> likely
    p = {pp: {"exceedance": None, "on_time_min_per_hr": 1.0,
              "target": report.PERIOD_TARGET[pp]}
         for pp in ("day", "evening", "night")}
    p["day"]["exceedance"] = 4.0   # +3 penalty => 7 > target 5
    likely = report.summarise(base(periods=p))
    assert likely["level"] == "likely"

    # heavy on-time -> strong
    p2 = {pp: {"exceedance": None, "on_time_min_per_hr": 12.0,
               "target": report.PERIOD_TARGET[pp]}
          for pp in ("day", "evening", "night")}
    strong = report.summarise(base(periods=p2))
    assert strong["level"] == "strong"

    # regular loud nights -> strong
    d2 = {f"2026-07-{i:02d}": {"night_55": 4, "night_60": 1}
          for i in range(1, 8)}
    strong2 = report.summarise(base(daily=d2))
    assert strong2["level"] == "strong"
