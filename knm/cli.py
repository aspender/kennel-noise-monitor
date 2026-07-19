"""Command-line interface.

Usage examples:
  knm devices
  knm session start --position garden-boundary --description "..." --height 1.4
  knm session end
  knm calibrate --ref 94 --serial CAL123
  knm run                       # capture from default device
  knm run --device "Scarlett"   # capture from named device
  knm run --source synthetic --duration 3600   # test without hardware
  knm status
  knm export --what intervals --out intervals.csv
  knm rebuild-intervals
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

import yaml

from . import calibration, capture
from .aggregate import rebuild_intervals
from .engine import Engine
from .storage import Store

DEFAULT_CONFIG = Path.home() / ".knm" / "config.yaml"

log = logging.getLogger("knm")


def load_config(path: str | None) -> dict:
    p = Path(path) if path else DEFAULT_CONFIG
    if p.exists():
        with open(p) as f:
            return yaml.safe_load(f) or {}
    return {}


def get_store(cfg: dict) -> Store:
    db = cfg.get("database", str(Path.home() / ".knm" / "knm.sqlite"))
    return Store(db)


def make_source_factory(args, cfg):
    fs = int(cfg.get("sample_rate", 48000))
    blocksize = int(cfg.get("blocksize", 4800))
    if args.source == "device":
        device = args.device or cfg.get("device")

        def factory():
            return capture.DeviceSource(fs=fs, device=device,
                                        blocksize=blocksize)
    elif args.source == "synthetic":

        def factory():
            return capture.SyntheticSource(
                fs=fs, blocksize=blocksize, duration_s=args.duration,
                realtime=args.realtime,
            )
    else:  # file

        def factory():
            return capture.FileSource(args.source, blocksize=blocksize,
                                      realtime=args.realtime)
    return factory, fs


# -- commands ---------------------------------------------------------------


def cmd_devices(args, cfg):
    print(capture.list_devices())


def cmd_session(args, cfg):
    store = get_store(cfg)
    if args.action == "start":
        active = store.active_session()
        if active:
            print(f"ending previous session {active[0]} first")
            store.end_session(active[0])
        sid = store.start_session(
            position_id=args.position, description=args.description or "",
            mic_height_m=args.height, weather_protection=args.protection or "",
            gain_note=args.gain_note or "", notes=args.notes or "",
        )
        print(f"session {sid} started (position: {args.position})")
    else:
        active = store.active_session()
        if not active:
            print("no active session")
            return
        store.end_session(active[0])
        print(f"session {active[0]} ended")
    store.close()


def cmd_calibrate(args, cfg):
    store = get_store(cfg)
    active = store.active_session()
    session_id = active[0] if active else None
    factory, fs = make_source_factory(args, cfg)
    print(
        f"Fit the calibrator on the mic, set it to {args.ref:.0f} dB, "
        f"then press Enter to measure {args.seconds}s..."
    )
    if not args.yes:
        input()
    with factory() as src:
        try:
            measured, levels = calibration.measure_tone(src, args.seconds)
        except calibration.CalibrationError as e:
            print(f"CALIBRATION FAILED: {e}")
            sys.exit(1)
    offset, drift = store.add_calibration(
        args.ref, measured, session_id,
        kind="initial" if store.latest_calibration() is None else "check",
        calibrator_serial=args.serial or "", notes=args.notes or "",
    )
    print(f"measured {measured:.2f} dBFS -> offset {offset:.2f} dB")
    if drift is not None:
        flag = "  ⚠ EXCEEDS 0.5 dB — investigate before continuing" \
            if abs(drift) > calibration.DRIFT_WARN_DB else ""
        print(f"drift from previous calibration: {drift:+.2f} dB{flag}")
    store.close()


def cmd_run(args, cfg):
    store = get_store(cfg)
    active = store.active_session()
    if not active:
        print("no active session — run `knm session start --position ...` first")
        sys.exit(1)
    cal = store.latest_calibration()
    if cal is None:
        if args.allow_uncalibrated:
            print("WARNING: running uncalibrated (levels are dBFS, not SPL)")
            offset = 0.0
        else:
            print("no calibration found — run `knm calibrate` first, or pass"
                  " --allow-uncalibrated")
            sys.exit(1)
    else:
        offset = cal[2]
        age_h = (time.time() - cal[1]) / 3600.0
        print(f"using calibration offset {offset:.2f} dB ({age_h:.1f} h old)")
        if age_h > cfg.get("calibration_max_age_hours", 24 * 7):
            print("WARNING: calibration older than configured maximum — "
                  "re-run `knm calibrate`")
    factory, fs = make_source_factory(args, cfg)
    engine = Engine(store, factory, fs, active[0], offset, cfg=cfg)
    engine.install_signal_handlers()
    print(f"logging (session {active[0]}, fs={fs}) — Ctrl-C to stop")
    engine.run()
    store.close()


def cmd_status(args, cfg):
    store = get_store(cfg)
    active = store.active_session()
    print(f"active session: {active if active else 'none'}")
    cal = store.latest_calibration()
    if cal:
        print(f"last calibration: offset {cal[2]:.2f} dB at "
              f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(cal[1]))}")
    n_sec = store.db.execute("SELECT COUNT(*) FROM seconds").fetchone()[0]
    n_int = store.db.execute("SELECT COUNT(*) FROM intervals").fetchone()[0]
    n_gap = store.db.execute("SELECT COUNT(*) FROM gaps").fetchone()[0]
    last = store.db.execute(
        "SELECT MAX(ts_utc) FROM seconds").fetchone()[0]
    print(f"seconds: {n_sec}   intervals: {n_int}   gaps: {n_gap}")
    # today's events + barking on-time
    day_start = time.mktime(time.strptime(
        time.strftime("%Y-%m-%d"), "%Y-%m-%d"))
    ev = store.db.execute(
        "SELECT COUNT(*), COALESCE(SUM(end_utc-start_utc),0),"
        " MAX(lafmax) FROM events WHERE start_utc>=?", (day_start,)
    ).fetchone()
    print(f"today: {ev[0]} events, on-time {ev[1]/60:.1f} min"
          + (f", max {ev[2]:.1f} dB LAFmax" if ev[2] else ""))
    wx = store.db.execute(
        "SELECT ts_utc, wind_ms, precip_mm, excluded FROM weather"
        " ORDER BY ts_utc DESC LIMIT 1").fetchone()
    if wx:
        print(f"weather: wind {wx[1]} m/s, precip {wx[2]} mm"
              f" ({'EXCLUDED' if wx[3] else 'ok'}) at "
              + time.strftime("%H:%M", time.localtime(wx[0])))
    if last:
        print(f"last data: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(last))}")
    recent = store.db.execute(
        "SELECT ts_utc, laeq, la90, lafmax, n_seconds, complete FROM intervals"
        " ORDER BY ts_utc DESC LIMIT 8").fetchall()
    if recent:
        print("\nrecent 15-min intervals (local time):")
        print("  start             LAeq   LA90   LAFmax  n    complete")
        for r in reversed(recent):
            print(f"  {time.strftime('%Y-%m-%d %H:%M', time.localtime(r[0]))}"
                  f"  {r[1]:5.1f}  {r[2]:5.1f}  {r[3]:6.1f}  {r[4]:4d}  {r[5]}")
    store.close()


def cmd_diary(args, cfg):
    store = get_store(cfg)
    if args.action == "add":
        ts = None
        if args.at:
            ts = time.mktime(time.strptime(args.at, "%Y-%m-%d %H:%M"))
        did = store.add_diary(args.text, ts)
        print(f"diary entry {did} added")
    else:
        since = time.time() - args.days * 86400
        rows = store.db.execute(
            "SELECT id, ts_utc, text FROM diary WHERE ts_utc>=?"
            " ORDER BY ts_utc", (since,)).fetchall()
        for r in rows:
            print(f"[{r[0]}] {time.strftime('%Y-%m-%d %H:%M', time.localtime(r[1]))}  {r[2]}")
        if not rows:
            print("no entries")
    store.close()


def cmd_events(args, cfg):
    store = get_store(cfg)
    since = time.time() - args.days * 86400
    rows = store.db.execute(
        "SELECT id, start_utc, end_utc, lafmax, laeq, background_db,"
        " clip_path, redacted FROM events WHERE start_utc>=?"
        " ORDER BY start_utc", (since,)).fetchall()
    print("  id  start                dur   LAFmax  LAeq   bg     clip")
    for r in rows:
        clip = "REDACTED" if r[7] else (Path(r[6]).name if r[6] else "-")
        print(f"{r[0]:4d}  {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(r[1]))}"
              f"  {r[2]-r[1]:4.0f}s  {r[3]:5.1f}  {r[4]:5.1f}  {r[5] if r[5] else 0:5.1f}  {clip}")
    if not rows:
        print("  (none)")
    store.close()


def cmd_clip(args, cfg):
    from .ring import RingWriter

    t0 = time.mktime(time.strptime(args.frm, "%Y-%m-%d %H:%M:%S"))
    t1 = time.mktime(time.strptime(args.to, "%Y-%m-%d %H:%M:%S"))
    r = RingWriter(int(cfg.get("sample_rate", 48000)), cfg.get("ring", {}))
    res = r.extract(t0, t1, args.out)
    if res is None:
        print("no ring audio for that period")
        sys.exit(1)
    path, digest = res
    print(f"wrote {path}\nsha256 {digest}")
    store = get_store(cfg)
    store.log_event("manual_clip", {"path": str(path), "sha256": digest,
                                    "from": args.frm, "to": args.to})
    store.close()


def cmd_redact(args, cfg):
    store = get_store(cfg)
    path = store.redact_event(args.event)
    if path:
        Path(path).unlink(missing_ok=True)
        print(f"event {args.event} redacted; clip deleted")
    else:
        print(f"event {args.event} marked redacted (no clip found)")
    store.log_event("redact", {"event_id": args.event})
    store.close()


def cmd_prune(args, cfg):
    from .ring import RingWriter

    r = RingWriter(int(cfg.get("sample_rate", 48000)), cfg.get("ring", {}))
    r.prune()
    # clip retention
    from .events import DEFAULTS as EV_DEFAULTS

    ev_cfg = {**EV_DEFAULTS, **cfg.get("events", {})}
    days = cfg.get("clips_retention_days", 365)
    cutoff = time.time() - days * 86400
    clips_dir = Path(str(ev_cfg["clips_dir"])).expanduser()
    n = 0
    if clips_dir.exists():
        for f in clips_dir.rglob("event_*"):
            try:
                if int(f.stem.split("_")[1]) < cutoff:
                    f.unlink()
                    n += 1
            except (IndexError, ValueError):
                continue
    print(f"pruned ring segments beyond retention; deleted {n} expired clips")


def cmd_weather(args, cfg):
    from . import weather as wx

    store = get_store(cfg)
    wcfg = {**wx.DEFAULTS, **cfg.get("weather", {})}
    if args.action == "backfill":
        end = time.strftime("%Y-%m-%d")
        start = time.strftime(
            "%Y-%m-%d", time.localtime(time.time() - args.days * 86400))
        rows = wx.fetch_archive(wcfg, start, end)
        for row in rows:
            row["excluded"] = wx.excluded(row, wcfg)
            store.write_weather(row)
        print(f"backfilled {len(rows)} hourly weather rows ({start}..{end})")
    else:  # now
        row = wx.fetch_current(wcfg)
        row["excluded"] = wx.excluded(row, wcfg)
        store.write_weather(row)
        print(row)
    store.close()


def cmd_report(args, cfg):
    from .report import generate

    from .util import exclude_tags_from_cfg

    store = get_store(cfg)
    try:
        out = generate(store, args.out, days=args.days,
                       date_from=getattr(args, "frm", None),
                       date_to=args.to,
                       bark_threshold=args.bark_threshold
                       if args.bark_threshold is not None
                       else cfg.get("classifier", {}).get("threshold", 0.4),
                       exclude_tags=exclude_tags_from_cfg(cfg))
    finally:
        store.close()
    print(f"report written to {out}")
    print("open in a browser and use Print → Save as PDF for a fixed copy")


def cmd_tune(args, cfg):
    from .tune import analyse, format_report
    from .util import exclude_tags_from_cfg

    store = get_store(cfg)
    try:
        res = analyse(store, days=args.days,
                      positive_tags=tuple(
                          t.strip().lower()
                          for t in args.positive_tags.split(",") if t.strip()),
                      exclude_tags=exclude_tags_from_cfg(cfg))
    finally:
        store.close()
    print(format_report(res))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=2, default=str)
        print(f"\nfull results written to {args.json}")


def cmd_fetch_model(args, cfg):
    from .classify import ClassifierUnavailable, fetch_model

    try:
        res = fetch_model(cfg.get("classifier", {}))
    except ClassifierUnavailable as e:
        print(f"fetch failed: {e}")
        sys.exit(1)
    print(f"model:     {res['model']} ({res['model_bytes']:,} bytes)")
    print(f"class map: {res['class_map']}")
    print(f"dog classes: {res['bark_classes']}")


def cmd_classify(args, cfg):
    from .classify import ClassifierUnavailable, classify_events
    from .util import exclude_tags_from_cfg

    store = get_store(cfg)
    try:
        res = classify_events(
            store, cfg.get("classifier", {}), days=args.days,
            threshold=args.threshold, auto_tag=args.auto_tag,
            rescore=args.rescore,
            exclude_tags=exclude_tags_from_cfg(cfg))
    except ClassifierUnavailable as e:
        print(f"classifier unavailable: {e}")
        sys.exit(1)
    finally:
        store.close()
    print(f"scored {res['scored']} events"
          + (f", auto-tagged {res['auto_tagged']} as bark"
             f" (threshold {res['threshold']})" if args.auto_tag else "")
          + (f", {res['failed']} failed" if res["failed"] else ""))


def cmd_dashboard(args, cfg):
    from .dashboard import serve

    db = str(Path(str(cfg.get(
        "database", Path.home() / ".knm" / "knm.sqlite"))).expanduser())
    live = str(cfg.get("live_file", "~/.knm/live.json"))
    httpd = serve(db, live, cfg, host=args.host, port=args.port)
    print(f"dashboard: http://{args.host}:{args.port}  (Ctrl-C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        httpd.shutdown()


def cmd_export(args, cfg):
    store = get_store(cfg)
    table = {"seconds": "seconds", "intervals": "intervals",
             "calibrations": "calibrations", "gaps": "gaps",
             "sessions": "sessions", "events": "events",
             "weather": "weather", "diary": "diary"}.get(args.what)
    if args.what == "tags":
        cur = store.db.execute(
            "SELECT et.event_id, t.name FROM event_tags et"
            " JOIN tags t ON t.id=et.tag_id ORDER BY et.event_id")
    else:
        cur = store.db.execute(f"SELECT * FROM {table} ORDER BY 1")
    cols = [d[0] for d in cur.description]
    out = Path(args.out)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(cur.fetchall())
    print(f"wrote {out}")
    store.close()


def cmd_rebuild(args, cfg):
    store = get_store(cfg)
    n = rebuild_intervals(store)
    print(f"rebuilt {n} interval rows (flagged rebuilt=1)")
    store.close()


# -- parser -----------------------------------------------------------------


def _add_source_args(p):
    p.add_argument("--source", default="device",
                   help="'device', 'synthetic', or a path to an audio file")
    p.add_argument("--device", default=None, help="input device name/index")
    p.add_argument("--duration", type=float, default=None,
                   help="seconds (synthetic source)")
    p.add_argument("--realtime", action="store_true",
                   help="pace file/synthetic sources in real time")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="knm", description="Kennel Noise Monitor")
    ap.add_argument("--config", default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("devices")

    ps = sub.add_parser("session")
    ps.add_argument("action", choices=["start", "end"])
    ps.add_argument("--position", help="position id, e.g. garden-boundary")
    ps.add_argument("--description")
    ps.add_argument("--height", type=float, help="mic height (m)")
    ps.add_argument("--protection", help="windshield/housing description")
    ps.add_argument("--gain-note", help="e.g. 'Scarlett gain at 3 o'clock mark'")
    ps.add_argument("--notes")

    pc = sub.add_parser("calibrate")
    pc.add_argument("--ref", type=float, default=94.0)
    pc.add_argument("--seconds", type=int, default=10)
    pc.add_argument("--serial", help="calibrator serial number")
    pc.add_argument("--notes")
    pc.add_argument("--yes", action="store_true", help="skip Enter prompt")
    _add_source_args(pc)

    pr = sub.add_parser("run")
    pr.add_argument("--allow-uncalibrated", action="store_true")
    _add_source_args(pr)

    sub.add_parser("status")

    pe = sub.add_parser("export")
    pe.add_argument("--what", required=True,
                    choices=["seconds", "intervals", "calibrations",
                             "gaps", "sessions", "events", "weather",
                             "diary", "tags"])
    pe.add_argument("--out", required=True)

    sub.add_parser("rebuild-intervals")

    pd = sub.add_parser("diary")
    pd.add_argument("action", choices=["add", "list"])
    pd.add_argument("text", nargs="?", default="")
    pd.add_argument("--at", help="'YYYY-MM-DD HH:MM' (default: now)")
    pd.add_argument("--days", type=int, default=7)

    pv = sub.add_parser("events")
    pv.add_argument("--days", type=int, default=1)

    pcl = sub.add_parser("clip")
    pcl.add_argument("--from", dest="frm", required=True,
                     help="'YYYY-MM-DD HH:MM:SS' local")
    pcl.add_argument("--to", required=True, help="'YYYY-MM-DD HH:MM:SS' local")
    pcl.add_argument("--out", required=True)

    prd = sub.add_parser("redact")
    prd.add_argument("--event", type=int, required=True)

    sub.add_parser("prune")

    pw = sub.add_parser("weather")
    pw.add_argument("action", choices=["now", "backfill"])
    pw.add_argument("--days", type=int, default=7)

    sub.add_parser("fetch-model")

    prp = sub.add_parser("report")
    prp.add_argument("--out", default="kennel-noise-report.html")
    prp.add_argument("--days", type=float, default=7,
                     help="report on the last N days (default 7)")
    prp.add_argument("--from", dest="frm", default=None,
                     help="YYYY-MM-DD (overrides --days)")
    prp.add_argument("--to", default=None, help="YYYY-MM-DD (inclusive)")
    prp.add_argument("--bark-threshold", type=float, default=None,
                     help="classifier threshold (default from config)")

    pt = sub.add_parser("tune")
    pt.add_argument("--days", type=float, default=30)
    pt.add_argument("--positive-tags", default="bark,howl",
                    help="comma-separated tags counted as dog vocalisation")
    pt.add_argument("--json", help="also write full results to this file")

    pcls = sub.add_parser("classify")
    pcls.add_argument("--days", type=float, default=7)
    pcls.add_argument("--threshold", type=float, default=None,
                      help="bark auto-tag threshold (default from config)")
    pcls.add_argument("--auto-tag", action="store_true",
                      help="tag events >= threshold as 'bark'")
    pcls.add_argument("--rescore", action="store_true",
                      help="re-score events that already have a score")

    pdash = sub.add_parser("dashboard")
    pdash.add_argument("--host", default="127.0.0.1",
                       help="use 0.0.0.0 for LAN access")
    pdash.add_argument("--port", type=int, default=8321)

    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)

    # session subcommand validation
    if args.cmd == "session" and args.action == "start" and not args.position:
        ap.error("session start requires --position")
    if args.cmd == "diary" and args.action == "add" and not args.text:
        ap.error("diary add requires text")

    {
        "devices": cmd_devices,
        "session": cmd_session,
        "calibrate": cmd_calibrate,
        "run": cmd_run,
        "status": cmd_status,
        "export": cmd_export,
        "rebuild-intervals": cmd_rebuild,
        "diary": cmd_diary,
        "events": cmd_events,
        "clip": cmd_clip,
        "redact": cmd_redact,
        "prune": cmd_prune,
        "weather": cmd_weather,
        "dashboard": cmd_dashboard,
        "classify": cmd_classify,
        "fetch-model": cmd_fetch_model,
        "tune": cmd_tune,
        "report": cmd_report,
    }[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
