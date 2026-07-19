"""Evidence report generator.

Produces a self-contained HTML document (print to PDF from any browser)
structured like a consultant survey report and aligned with the ANC ProPG
dog-kennels methodology:

  1. Methodology & instrumentation (sessions, calibrations, mic cal,
     gaps, honesty statement re non-Class-1 chain)
  2. Daily summaries (events, barking on-time, night LAFmax counts)
  3. Period assessment (day/evening/night): representative background
     LA90, bark level with on-time correction, indicative DVL worksheet
  4. Night-time LAFmax vs WHO-based criterion (55-60 dB external)
  5. Diary correlation (notes matched to measured events)
  6. Audio evidence appendix (loudest bark events with SHA-256 hashes)

'Bark events' = events tagged with a dog tag (bark/howl by default), or
untagged events with bark_score >= the configured threshold. Events
tagged only with non-dog tags are excluded.

All numbers are computed from weather-valid, complete 15-minute intervals
where applicable; exclusions are reported, never hidden.
"""

from __future__ import annotations

import html
import math
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from . import __version__

DOG_TAGS = ("bark", "howl")
EPS = 1e-30

# ProPG periods (local time)
PERIODS = {
    "day": (7, 19),        # 07:00-19:00
    "evening": (19, 23),   # 19:00-23:00
    "night": (23, 7),      # 23:00-07:00 (wraps)
}
PERIOD_TARGET = {"day": 5.0, "evening": 5.0, "night": 0.0}  # DVL - LA90


def _local(ts: float) -> time.struct_time:
    return time.localtime(ts)


def period_of(ts: float) -> str:
    h = _local(ts).tm_hour
    if 7 <= h < 19:
        return "day"
    if 19 <= h < 23:
        return "evening"
    return "night"


def _date_str(ts: float) -> str:
    return time.strftime("%Y-%m-%d", _local(ts))


def _fmt_dt(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", _local(ts))


def energy_avg(levels, weights=None) -> float | None:
    levels = [l for l in levels if l is not None]
    if not levels:
        return None
    e = np.power(10.0, np.asarray(levels, dtype=float) / 10.0)
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        return float(10.0 * np.log10(np.sum(e * w) / np.sum(w) + EPS))
    return float(10.0 * np.log10(np.mean(e) + EPS))


# ---------------------------------------------------------------------------
# data gathering
# ---------------------------------------------------------------------------

def gather(store, t_from: float, t_to: float,
           bark_threshold: float = 0.4,
           dog_tags=DOG_TAGS, exclude_tags=()) -> dict:
    exclude_tags = {t.strip().lower() for t in exclude_tags}
    db = store.db

    sessions = [dict(zip([c[0] for c in db.execute(
        "SELECT * FROM sessions LIMIT 0").description], r))
        for r in db.execute(
            "SELECT * FROM sessions WHERE started_utc<=? AND"
            " (ended_utc IS NULL OR ended_utc>=?)", (t_to, t_from))]
    calibrations = [dict(r) for r in _dict_rows(db,
        "SELECT * FROM calibrations WHERE ts_utc BETWEEN ? AND ?"
        " ORDER BY ts_utc", (t_from - 7 * 86400, t_to))]
    gaps = [dict(r) for r in _dict_rows(db,
        "SELECT * FROM gaps WHERE started_utc BETWEEN ? AND ?",
        (t_from, t_to))]
    mic_cal = db.execute(
        "SELECT detail FROM events_log WHERE kind='mic_cal_loaded'"
        " ORDER BY ts_utc DESC LIMIT 1").fetchone()

    # weather exclusion lookup: hour bucket -> excluded
    wx_excl = {}
    for r in db.execute(
            "SELECT ts_utc, excluded FROM weather WHERE ts_utc BETWEEN ?"
            " AND ?", (t_from - 3600, t_to + 3600)):
        wx_excl[int(r[0] // 3600)] = max(
            wx_excl.get(int(r[0] // 3600), 0), r[1])

    intervals = []
    for r in _dict_rows(db,
            "SELECT * FROM intervals WHERE ts_utc>=? AND ts_utc<?"
            " ORDER BY ts_utc", (t_from, t_to)):
        d = dict(r)
        d["wx_excluded"] = wx_excl.get(int(d["ts_utc"] // 3600), 0)
        d["valid"] = bool(d["complete"]) and not d["wx_excluded"]
        d["period"] = period_of(d["ts_utc"])
        intervals.append(d)

    events = []
    for r in _dict_rows(db,
            "SELECT e.*, GROUP_CONCAT(t.name) AS tag_csv FROM events e"
            " LEFT JOIN event_tags et ON et.event_id=e.id"
            " LEFT JOIN tags t ON t.id=et.tag_id"
            " WHERE e.start_utc>=? AND e.start_utc<? AND e.redacted=0"
            " GROUP BY e.id ORDER BY e.start_utc", (t_from, t_to)):
        d = dict(r)
        tags = set((d.pop("tag_csv") or "").split(",")) - {""}
        d["tags"] = sorted(tags)
        if tags & exclude_tags:
            # e.g. the household's own dog: not kennel evidence
            d["is_bark"], d["bark_basis"] = False, "excluded"
        elif tags & set(dog_tags):
            d["is_bark"], d["bark_basis"] = True, "tagged"
        elif tags:
            d["is_bark"], d["bark_basis"] = False, "tagged-other"
        elif d["bark_score"] is not None:
            d["is_bark"] = d["bark_score"] >= bark_threshold
            d["bark_basis"] = "classifier"
        else:
            d["is_bark"], d["bark_basis"] = True, "unclassified"
        d["duration"] = d["end_utc"] - d["start_utc"]
        d["period"] = period_of(d["start_utc"])
        events.append(d)
    barks = [e for e in events if e["is_bark"]]

    diary = [dict(r) for r in _dict_rows(db,
        "SELECT * FROM diary WHERE ts_utc BETWEEN ? AND ? ORDER BY ts_utc",
        (t_from, t_to))]
    # correlate diary with bark events within +/- 10 min
    for d in diary:
        near = [e for e in barks
                if abs(e["start_utc"] - d["ts_utc"]) <= 600]
        d["matched_events"] = [e["id"] for e in near[:10]]
        d["matched_max_lafmax"] = max(
            (e["lafmax"] for e in near), default=None)

    # daily summaries
    daily: dict[str, dict] = {}
    day_cursor = datetime.fromtimestamp(t_from).replace(
        hour=0, minute=0, second=0, microsecond=0)
    while day_cursor.timestamp() < t_to:
        daily[day_cursor.strftime("%Y-%m-%d")] = {
            "events": 0, "barks": 0, "on_time_s": 0.0,
            "max_lafmax": None, "night_55": 0, "night_60": 0,
            "night_peak_other": 0,
            "on_time_by_hour": [0.0] * 24,
        }
        day_cursor += timedelta(days=1)
    for e in events:
        d = daily.get(_date_str(e["start_utc"]))
        if d is None:
            continue
        d["events"] += 1
        if not e["is_bark"]:
            continue
        d["barks"] += 1
        d["on_time_s"] += e["duration"]
        d["max_lafmax"] = e["lafmax"] if d["max_lafmax"] is None \
            else max(d["max_lafmax"], e["lafmax"])
        lt = _local(e["start_utc"])
        d["on_time_by_hour"][lt.tm_hour] += e["duration"]
        if e["period"] == "night" and e["lafmax"] >= 55.0:
            # conservative: only count the event against the WHO-style
            # night criterion if its loudest moment was attributed to dog
            # vocalisation (or attribution is unavailable AND the event
            # was human-verified as barking)
            peak = e.get("peak_class")
            peak_is_dog = (peak == "dog"
                           or (peak is None and e["bark_basis"] == "tagged"))
            if peak_is_dog:
                d["night_55"] += 1
                if e["lafmax"] >= 60.0:
                    d["night_60"] += 1
            else:
                d["night_peak_other"] += 1

    # period assessment
    periods = {}
    for p in PERIODS:
        p_ints = [i for i in intervals if i["period"] == p]
        valid = [i for i in p_ints if i["valid"]]
        p_barks = [e for e in barks if e["period"] == p]
        la90s = [i["la90"] for i in valid if i["la90"] is not None]
        bg = float(np.percentile(la90s, 25)) if la90s else None
        on_time = sum(e["duration"] for e in p_barks)
        present_s = len(valid) * 900
        bark_laeq = energy_avg([e["laeq"] for e in p_barks],
                               [e["duration"] for e in p_barks]) \
            if p_barks else None
        corrected = None
        if bark_laeq is not None and present_s > 0 and on_time > 0:
            corrected = bark_laeq + 10.0 * math.log10(on_time / present_s)
        periods[p] = {
            "intervals": len(p_ints), "valid_intervals": len(valid),
            "background_la90": bg,
            "laeq": energy_avg([i["laeq"] for i in valid]),
            "bark_events": len(p_barks),
            "on_time_s": round(on_time, 1),
            "on_time_min_per_hr": round(
                (on_time / 60.0) / (present_s / 3600.0), 2)
            if present_s else None,
            "bark_laeq": bark_laeq,
            "on_time_corrected_level": corrected,
            "exceedance": (corrected - bg)
            if corrected is not None and bg is not None else None,
            "target": PERIOD_TARGET[p],
        }

    n_class = sum(1 for e in events if e["bark_basis"] == "classifier")
    n_unclass = sum(1 for e in events if e["bark_basis"] == "unclassified")
    out = {
        "generated_utc": time.time(),
        "version": __version__,
        "t_from": t_from, "t_to": t_to,
        "bark_threshold": bark_threshold,
        "dog_tags": list(dog_tags),
        "sessions": sessions, "calibrations": calibrations,
        "mic_cal": mic_cal[0] if mic_cal else None,
        "gaps": gaps,
        "gap_total_s": round(sum(g["ended_utc"] - g["started_utc"]
                                 for g in gaps), 1),
        "intervals_total": len(intervals),
        "intervals_valid": sum(1 for i in intervals if i["valid"]),
        "intervals_wx_excluded": sum(
            1 for i in intervals if i["wx_excluded"]),
        "events_total": len(events),
        "barks_total": len(barks),
        "excluded_events": sum(
            1 for e in events if e["bark_basis"] == "excluded"),
        "exclude_tags": sorted(exclude_tags),
        "bark_basis_counts": {
            "tagged": sum(1 for e in barks if e["bark_basis"] == "tagged"),
            "classifier": sum(
                1 for e in barks if e["bark_basis"] == "classifier"),
            "unclassified": n_unclass,
        },
        "classified_events": n_class,
        "daily": daily,
        "periods": periods,
        "diary": diary,
        "top_events": sorted(barks, key=lambda e: e["lafmax"],
                             reverse=True)[:25],
        "intervals": intervals,
    }
    out["summary"] = summarise(out)
    return out


def _dict_rows(db, sql, args):
    cur = db.execute(sql, args)
    cols = [c[0] for c in cur.description]
    for row in cur.fetchall():
        yield dict(zip(cols, row))


# ---------------------------------------------------------------------------
# SVG charts (no JS — the document must be self-contained and printable)
# ---------------------------------------------------------------------------

def _figure(caption: str, svg: str) -> str:
    return (f"<figure class='chart'><figcaption>{html.escape(caption)}"
            f"</figcaption>{svg}</figure>")


def _svg_bars(pairs, width=700, height=190, unit="", color="#2c6fb0",
              title="") -> str:
    if not pairs:
        return ""
    n = len(pairs)
    vmax = max(v for _, v in pairs) or 1.0
    bw = width / n
    top = 16           # headroom for value labels above the tallest bar
    label_area = 46    # room below the axis for rotated tick labels
    plot_h = height - top
    total_h = height + label_area
    parts = [f'<svg viewBox="0 0 {width} {total_h}" '
             f'xmlns="http://www.w3.org/2000/svg" role="img" '
             f'preserveAspectRatio="xMidYMid meet">']
    for i, (label, v) in enumerate(pairs):
        h = plot_h * v / vmax
        x = i * bw
        parts.append(
            f'<rect x="{x + 1:.1f}" y="{top + plot_h - h:.1f}" '
            f'width="{bw - 2:.1f}" height="{h:.1f}" fill="{color}"/>')
        if v > 0:
            parts.append(
                f'<text x="{x + bw / 2:.1f}" y="{top + plot_h - h - 4:.1f}"'
                f' font-size="9" fill="#333" text-anchor="middle">'
                f'{v:.0f}{unit}</text>')
        step = max(1, n // 14)
        if i % step == 0:
            lx, ly = x + bw / 2, height + 14
            parts.append(
                f'<text x="{lx:.1f}" y="{ly}" '
                f'font-size="9" fill="#666" text-anchor="end" '
                f'transform="rotate(-40 {lx:.1f} {ly})">'
                f'{html.escape(str(label))}</text>')
    # baseline
    parts.append(f'<line x1="0" y1="{top + plot_h}" x2="{width}" '
                 f'y2="{top + plot_h}" stroke="#bbb" stroke-width="1"/>')
    parts.append("</svg>")
    return _figure(title, "".join(parts)) if title else "".join(parts)


# ---------------------------------------------------------------------------
# plain-language summary
# ---------------------------------------------------------------------------

MIN_IMPULSIVITY_PENALTY = 3.0  # ProPG: 'just perceptible' barking


def summarise(d: dict) -> dict:
    """Plain-language conclusion for non-specialist readers, derived from
    the ProPG criteria. Levels: strong / likely / present / minimal.
    Deliberately explanatory, not evidential."""
    reasons: list[str] = []
    caveats: list[str] = []
    score = 0

    def period_name(p):
        return {"day": "daytime", "evening": "evening",
                "night": "night-time"}[p]

    for p, v in d["periods"].items():
        target = v["target"]
        # exceedance including the minimum defensible impulsivity penalty
        if v["exceedance"] is not None:
            adj = v["exceedance"] + MIN_IMPULSIVITY_PENALTY
            if adj > target + 5:
                score = max(score, 3)
                reasons.append(
                    f"During the {period_name(p)}, kennel barking exceeded "
                    f"the background sound level by well over the guidance "
                    f"target (by about {adj - target:.0f} dB more than the "
                    f"level at which the guidance says a significant impact "
                    f"is unlikely), even before stronger character "
                    f"penalties are considered.")
            elif adj > target:
                score = max(score, 2)
                reasons.append(
                    f"During the {period_name(p)}, kennel barking exceeded "
                    f"the background sound level by more than the guidance "
                    f"target once the minimum allowance for the intrusive "
                    f"character of barking is included.")
        ot = v["on_time_min_per_hr"]
        if ot is not None:
            if ot >= 10:
                score = max(score, 3)
                reasons.append(
                    f"Dogs were audibly barking for about {ot:.0f} minutes "
                    f"in every hour of the {period_name(p)} on average — at "
                    f"or above the 10 minutes/hour the guidance uses as its "
                    f"assessment assumption for a working kennels.")
            elif ot >= 5:
                score = max(score, 2)
                reasons.append(
                    f"Dogs were audibly barking for about {ot:.0f} minutes "
                    f"per hour of the {period_name(p)} on average.")

    # night-time awakenings (WHO-based)
    ndays = max(1, len(d["daily"]))
    nights_55 = sum(1 for s in d["daily"].values() if s["night_55"] > 0)
    total_55 = sum(s["night_55"] for s in d["daily"].values())
    if nights_55:
        frac = nights_55 / ndays
        msg = (f"Barking loud enough to risk waking residents with a "
               f"window open (55 dB or more outside) occurred at night on "
               f"{nights_55} of {ndays} days"
               + (f", {total_55 / nights_55:.1f} times per affected night "
                  f"on average" if total_55 else "") + ".")
        if frac >= 0.5 or total_55 / ndays >= 3:
            score = max(score, 3)
        else:
            score = max(score, 2)
        reasons.append(msg)

    night_diary = [x for x in d["diary"]
                   if x["matched_events"] and period_of(x["ts_utc"]) == "night"]
    if night_diary:
        reasons.append(
            f"On {len(night_diary)} occasion(s) residents recorded being "
            f"disturbed at night at times when the equipment independently "
            f"measured loud barking.")

    if score == 0 and d["barks_total"] > 0:
        score = 1
        reasons.append(
            "Kennel barking was detected but remained below the levels and "
            "durations at which the guidance indicates a significant "
            "impact is likely.")
    if d["barks_total"] == 0:
        reasons.append("No significant kennel barking was detected in this "
                       "period.")

    # caveats
    span_days = (d["t_to"] - d["t_from"]) / 86400
    if span_days < 7:
        caveats.append(f"This covers only {span_days:.1f} days; the "
                       "guidance expects surveys to span the operating "
                       "pattern including weekends.")
    if d["intervals_total"] and \
            d["intervals_valid"] / d["intervals_total"] < 0.5:
        caveats.append("Less than half of the measurement intervals were "
                       "usable (weather or coverage), so levels are less "
                       "certain.")
    if d["bark_basis_counts"]["unclassified"]:
        caveats.append(f"{d['bark_basis_counts']['unclassified']} events "
                       "have not yet been verified as kennel barking.")

    level = ["minimal", "present", "likely", "strong"][score]
    headline = {
        "strong": "The measurements strongly indicate a noise problem "
                  "from the kennels.",
        "likely": "The measurements indicate a likely noise problem from "
                  "the kennels.",
        "present": "Kennel noise is measurable at this property but, in "
                   "this period, sat below the guidance criteria for a "
                   "significant impact.",
        "minimal": "No significant kennel noise was measured in this "
                   "period.",
    }[level]
    return {"level": level, "headline": headline, "reasons": reasons,
            "caveats": caveats}


def _heat_color(minutes: float, saturate: float = 10.0) -> str:
    """White -> amber -> red, saturating at the ProPG 10 min/hour."""
    if minutes <= 0:
        return "#f4f6f8"
    a = min(1.0, minutes / saturate)
    # blend from light amber to deep red
    r = 255
    g = int(224 - 154 * a)
    b = int(178 - 148 * a)
    return f"rgb({r},{g},{b})"


def _svg_heatmap(daily: dict, cell=24, saturate=10.0) -> str:
    """Day (rows) x hour (cols) heat-map of barking on-time (minutes)."""
    dates = sorted(daily.keys())
    if not dates:
        return ""
    left, top = 74, 16
    w = left + 24 * cell + 10
    h = top + len(dates) * cell + 34
    parts = [f'<svg viewBox="0 0 {w} {h}" '
             f'xmlns="http://www.w3.org/2000/svg" role="img" '
             f'preserveAspectRatio="xMidYMid meet">']
    for hh in range(24):
        parts.append(f'<text x="{left + hh * cell + cell / 2:.0f}" '
                     f'y="{top - 5}" font-size="9" fill="#666" '
                     f'text-anchor="middle">{hh:02d}</text>')
    for i, date in enumerate(dates):
        y = top + i * cell
        parts.append(f'<text x="{left - 6}" y="{y + cell / 2 + 3:.0f}" '
                     f'font-size="9" fill="#666" text-anchor="end">'
                     f'{html.escape(date)}</text>')
        hours = daily[date]["on_time_by_hour"]
        for hh in range(24):
            mins = hours[hh] / 60.0
            parts.append(
                f'<rect x="{left + hh * cell}" y="{y}" '
                f'width="{cell - 1}" height="{cell - 1}" '
                f'fill="{_heat_color(mins, saturate)}">'
                f'<title>{html.escape(date)} {hh:02d}:00 — '
                f'{mins:.1f} min</title></rect>')
            if mins >= 0.95:
                shade = "#7a2a1a" if mins < saturate * 0.7 else "#fff"
                parts.append(
                    f'<text x="{left + hh * cell + (cell - 1) / 2:.0f}" '
                    f'y="{y + cell / 2 + 3:.0f}" font-size="8" '
                    f'fill="{shade}" text-anchor="middle">'
                    f'{mins:.0f}</text>')
    # legend
    ly = top + len(dates) * cell + 12
    parts.append(f'<text x="{left}" y="{ly + 9}" font-size="9" '
                 f'fill="#666">0</text>')
    for k in range(20):
        parts.append(
            f'<rect x="{left + 14 + k * 8}" y="{ly}" width="8" height="12" '
            f'fill="{_heat_color(saturate * (k + 0.5) / 20, saturate)}"/>')
    parts.append(f'<text x="{left + 14 + 20 * 8 + 4}" y="{ly + 9}" '
                 f'font-size="9" fill="#666">≥{saturate:.0f} min/hr '
                 f'(ProPG indicator)</text>')
    parts.append("</svg>")
    return _figure(
        f"Barking on-time heat-map (minutes per hour; colour saturates "
        f"at the ProPG indicator of {saturate:.0f})", "".join(parts))


# ---------------------------------------------------------------------------
# HTML rendering
# ---------------------------------------------------------------------------

CSS = """
body { font: 13px/1.5 -apple-system, "Segoe UI", Georgia, serif;
       color:#1a1a1a; max-width:860px; margin:2em auto; padding:0 1em; }
h1 { font-size:22px; border-bottom:2px solid #2c6fb0; padding-bottom:6px; }
h2 { font-size:16px; margin-top:1.8em; color:#2c6fb0; }
table { border-collapse:collapse; width:100%; font-size:12px; margin:0.6em 0; }
th, td { border:1px solid #ccc; padding:4px 7px; text-align:left; }
th { background:#eef3f8; }
td.n, th.n { text-align:right; font-variant-numeric:tabular-nums; }
.note { background:#fff8e6; border:1px solid #e6d9a8; padding:10px 14px;
        border-radius:4px; font-size:12px; }
figure.chart { margin:1.6em 0; }
figure.chart figcaption { font-size:12px; font-weight:600; color:#333;
        margin-bottom:8px; }
figure.chart svg { display:block; width:100%; height:auto;
        max-width:820px; }
.summary { border-radius:4px; padding:12px 16px; margin:1em 0; }
.summary h3 { margin:0 0 6px; font-size:15px; }
.summary p { margin:6px 0; }
.sum-strong  { background:#fbeae7; border:1px solid #d9a79e; }
.sum-likely  { background:#fdf3e4; border:1px solid #dbc08e; }
.sum-present { background:#eef3f8; border:1px solid #a9c2da; }
.sum-minimal { background:#ecf5ee; border:1px solid #a4c9ae; }
.small { color:#555; font-size:11px; }
.exceed { color:#a33; font-weight:600; }
.ok { color:#2a7a45; }
@media print { body { margin:0.5em; } h2 { page-break-after:avoid; } }
"""


def _td(v, dp=1):
    if v is None:
        return "<td class='n'>–</td>"
    return f"<td class='n'>{v:.{dp}f}</td>"


def render_html(d: dict) -> str:
    r = []
    a = r.append
    a("<!DOCTYPE html><html><head><meta charset='utf-8'>")
    a(f"<title>Kennel noise monitoring report</title>")
    a(f"<style>{CSS}</style></head><body>")
    a("<h1>Kennel Noise Monitoring Report</h1>")
    a(f"<p><b>Measurement period:</b> {_fmt_dt(d['t_from'])} to "
      f"{_fmt_dt(d['t_to'])}<br>"
      f"<b>Receptor:</b> residential property near Croft Farm Boarding "
      f"Kennels, Cherry Tree Lane, Wheathampstead<br>"
      f"<b>Generated:</b> {_fmt_dt(d['generated_utc'])} · "
      f"Kennel Noise Monitor v{d['version']}</p>")

    # plain-language summary (explanatory, not evidential)
    s = d.get("summary") or summarise(d)
    a(f"<div class='summary sum-{s['level']}'>")
    a("<h3>Summary in plain language</h3>")
    a(f"<p><b>{html.escape(s['headline'])}</b></p>")
    a("<p>This section is an aid to reading the technical data that "
      "follows; it applies the tests set out in the Association of Noise "
      "Consultants' guidance on noise from dog kennels to the "
      "measurements in this report. It is an interpretation, not a formal "
      "assessment: that judgement rests with a qualified assessor or the "
      "council's Environmental Health officers.</p>")
    for reason in s["reasons"]:
        a(f"<p>• {html.escape(reason)}</p>")
    for c in s["caveats"]:
        a(f"<p class='small'>Caveat: {html.escape(c)}</p>")
    a("</div>")

    a("<div class='note'><b>Status of this evidence.</b> Measurements were "
      "made with a calibrated measurement microphone and documented "
      "methodology aligned with the ANC Professional Practice Guidance on "
      "noise from dog kennels, but the instrument chain is not an "
      "IEC 61672 Class 1 sound level meter and this document is not a "
      "compliant BS 4142 / ProPG assessment. It is indicative evidence of "
      "the pattern, level, timing and frequency of kennel noise, intended "
      "to support complaint investigation by the local authority.</div>")

    # 1. methodology
    a("<h2>1. Instrumentation and methodology</h2>")
    a("<p>Continuous unattended logging of A-weighted sound pressure "
      "levels (1-second LAeq, LAFmax, LAFmin, LCpeak; Fast time weighting "
      "per IEC 61672-1 filter definitions), aggregated to clock-aligned "
      "15-minute intervals (LAeq, LAFmax, LA90, LA50, LA10). Bark events "
      "detected against a rolling background with audio clips retained "
      "and SHA-256 hashed at capture. Weather from Open-Meteo; intervals "
      "with wind &gt; 5 m/s or rain are excluded from assessment values "
      "(but retained in the record).</p>")
    if d["sessions"]:
        a("<table><tr><th>Session</th><th>Position</th><th>Mic height</th>"
          "<th>Protection</th><th>Started</th><th>Notes</th></tr>")
        for s in d["sessions"]:
            a(f"<tr><td>{s['id']}</td>"
              f"<td>{html.escape(s['position_id'] or '')}: "
              f"{html.escape(s['description'] or '')}</td>"
              f"<td class='n'>{s['mic_height_m'] or '–'} m</td>"
              f"<td>{html.escape(s['weather_protection'] or '')}</td>"
              f"<td>{_fmt_dt(s['started_utc'])}</td>"
              f"<td>{html.escape(s['notes'] or '')}</td></tr>")
        a("</table>")
    if d["calibrations"]:
        a("<p><b>Calibration</b> (94 dB @ 1 kHz acoustic calibrator):</p>")
        a("<table><tr><th>When</th><th>Kind</th><th class='n'>Offset dB</th>"
          "<th class='n'>Drift dB</th><th>Calibrator</th></tr>")
        for c in d["calibrations"]:
            drift = c["drift_from_previous_db"]
            flag = " ⚠" if drift is not None and abs(drift) > 0.5 else ""
            a(f"<tr><td>{_fmt_dt(c['ts_utc'])}</td><td>{c['kind']}</td>"
              f"{_td(c['offset_db'], 2)}"
              f"<td class='n'>{'' if drift is None else f'{drift:+.2f}'}"
              f"{flag}</td>"
              f"<td>{html.escape(c['calibrator_serial'] or '')}</td></tr>")
        a("</table>")
    if d["mic_cal"]:
        a(f"<p class='small'>Per-unit microphone frequency-response "
          f"compensation active: {html.escape(str(d['mic_cal']))}</p>")
    a(f"<p class='small'>Data coverage: {d['intervals_total']} fifteen-min "
      f"intervals recorded, {d['intervals_valid']} valid for assessment "
      f"({d['intervals_wx_excluded']} weather-excluded); "
      f"{len(d['gaps'])} capture gaps totalling {d['gap_total_s']} s.</p>")
    bb = d["bark_basis_counts"]
    a(f"<p class='small'>Event attribution: {d['barks_total']} of "
      f"{d['events_total']} detected events treated as dog vocalisation — "
      f"{bb['tagged']} by human tag, {bb['classifier']} by classifier "
      f"(threshold {d['bark_threshold']}), {bb['unclassified']} "
      f"unclassified (counted as barks pending review; run `knm classify`"
      f" to resolve).")
    if d.get("excluded_events"):
        a(f" {d['excluded_events']} events tagged "
          f"{'/'.join(d['exclude_tags'])} (the household's own dog) are "
          f"excluded from all kennel-noise figures in this report.")
    a("</p>")

    # 2. daily summaries
    a("<h2>2. Daily summary</h2>")
    a("<table><tr><th>Date</th><th class='n'>Events</th>"
      "<th class='n'>Dog events</th><th class='n'>On-time (min)</th>"
      "<th class='n'>Max LAFmax</th>"
      "<th class='n'>Night ≥55 dB</th><th class='n'>Night ≥60 dB</th></tr>")
    for date, s in sorted(d["daily"].items()):
        a(f"<tr><td>{date}</td><td class='n'>{s['events']}</td>"
          f"<td class='n'>{s['barks']}</td>"
          f"<td class='n'>{s['on_time_s'] / 60:.1f}</td>"
          f"{_td(s['max_lafmax'])}"
          f"<td class='n'>{s['night_55']}</td>"
          f"<td class='n'>{s['night_60']}</td></tr>")
    a("</table>")
    n_peak_other = sum(s["night_peak_other"] for s in d["daily"].values())
    a("<p class='small'>Night ≥55/≥60 dB counts are conservative: an "
      "event is only counted if the loudest moment of its recording was "
      "attributed to dog vocalisation by audio classification (or the "
      "event was verified by a listener). ")
    if n_peak_other:
        a(f"{n_peak_other} loud night event(s) containing barking were "
          f"NOT counted because their peak was attributed to another "
          f"source (e.g. aircraft, birdsong, wind).")
    a("</p>")
    a(_svg_bars([(date[5:], s["on_time_s"] / 60)
                 for date, s in sorted(d["daily"].items())],
                unit="m", title="Daily barking on-time (minutes)"))
    hours = np.zeros(24)
    ndays = max(1, len(d["daily"]))
    for s in d["daily"].values():
        hours += np.asarray(s["on_time_by_hour"])
    a(_svg_bars([(f"{h:02d}", hours[h] / ndays / 60) for h in range(24)],
                unit="", color="#b0622c",
                title="Mean barking on-time by hour of day "
                      "(minutes/hour; ProPG indicator: 10)"))
    a(_svg_heatmap(d["daily"]))
    a("<p class='small'>Each cell is one hour of one day; the number shown "
      "is barking on-time in minutes (shown from 1 minute). Red cells "
      "meet or approach the ProPG on-time indicator of 10 minutes per "
      "hour.</p>")

    # 3. period assessment
    a("<h2>3. Assessment by period (ANC ProPG framework)</h2>")
    a("<table><tr><th>Period</th><th class='n'>Valid intervals</th>"
      "<th class='n'>Background LA90*</th><th class='n'>Period LAeq</th>"
      "<th class='n'>Dog events</th><th class='n'>On-time min/hr</th>"
      "<th class='n'>Bark LAeq</th><th class='n'>On-time-corrected**</th>"
      "<th class='n'>Exceedance over LA90</th></tr>")
    for p, v in d["periods"].items():
        exc = v["exceedance"]
        exc_cell = "<td class='n'>–</td>" if exc is None else (
            f"<td class='n {'exceed' if exc > v['target'] else 'ok'}'>"
            f"{exc:+.1f} dB (target ≤{v['target']:+.0f})</td>")
        a(f"<tr><td>{p} ({PERIODS[p][0]:02d}:00–{PERIODS[p][1]:02d}:00)"
          f"</td><td class='n'>{v['valid_intervals']}/{v['intervals']}</td>"
          f"{_td(v['background_la90'])}{_td(v['laeq'])}"
          f"<td class='n'>{v['bark_events']}</td>"
          f"{_td(v['on_time_min_per_hr'], 2)}{_td(v['bark_laeq'])}"
          f"{_td(v['on_time_corrected_level'])}{exc_cell}</tr>")
    a("</table>")
    a("<p class='small'>* 25th percentile of LA90 over weather-valid "
      "complete intervals (conservative, per ProPG §8). "
      "** bark LAeq (duration-weighted) + 10·log₁₀(on-time / measurement "
      "time), i.e. the level normalised to the whole period, before any "
      "character correction.</p>")
    a("<div class='note'><b>Indicative DVL.</b> The ProPG Dog Vocalisation "
      "Level adds acoustic-feature penalties to the on-time-corrected "
      "level: impulsivity up to +9 dB (barking that is highly perceptible "
      "at the receptor), intermittency +3 dB, other characteristics up to "
      "+3 dB. These are subjective judgements to be made by a competent "
      "assessor listening at the receptor; even the minimum defensible "
      "impulsivity penalty (+3 dB) should be added to the exceedance "
      "figures above when comparing against the targets "
      "(≤+5 dB day/evening, ≤0 dB night).</div>")

    # 4. diary correlation
    a("<h2>4. Resident diary correlated with measured events</h2>")
    if d["diary"]:
        a("<table><tr><th>When</th><th>Note</th>"
          "<th class='n'>Matched dog events (±10 min)</th>"
          "<th class='n'>Max LAFmax of matches</th></tr>")
        for e in d["diary"]:
            a(f"<tr><td>{_fmt_dt(e['ts_utc'])}</td>"
              f"<td>{html.escape(e['text'])}</td>"
              f"<td class='n'>{len(e['matched_events'])}</td>"
              f"{_td(e['matched_max_lafmax'])}</tr>")
        a("</table>")
        a("<p class='small'>Retrospective entries store both the time the "
          "observation refers to and the time it was written.</p>")
    else:
        a("<p>No diary entries in the period.</p>")

    # 5. clip appendix
    a("<h2>5. Audio evidence appendix (25 loudest dog events)</h2>")
    a("<table><tr><th>Event</th><th>Start</th><th class='n'>Dur s</th>"
      "<th class='n'>LAFmax</th><th class='n'>LAeq</th><th>Basis</th>"
      "<th>Peak sound</th><th>Also present</th>"
      "<th>Clip SHA-256</th></tr>")
    for e in d["top_events"]:
        sha = e.get("clip_sha256")
        peak = e.get("peak_class")
        peak_cell = "—" if not peak else (
            "dog" if peak == "dog"
            else f"<span class='exceed'>{html.escape(peak)}</span>")
        others = [t for t in e.get("tags", [])
                  if t not in ("bark", "howl")]
        a(f"<tr><td>#{e['id']}</td><td>{_fmt_dt(e['start_utc'])}</td>"
          f"<td class='n'>{e['duration']:.0f}</td>{_td(e['lafmax'])}"
          f"{_td(e['laeq'])}<td>{e['bark_basis']}</td>"
          f"<td>{peak_cell}</td>"
          f"<td class='small'>{html.escape(', '.join(others)) or ''}</td>"
          f"<td class='small'>{(sha or '—')[:32]}</td></tr>")
    a("</table>")
    a("<p class='small'>'Peak sound' is the audio classifier's attribution "
      "of the loudest moment in the clip; where this is not dog "
      "vocalisation (marked red), the LAFmax figure should not be read as "
      "the level of barking, though barking is present in the recording. "
      "'Also present' lists other sound sources tagged in the event.</p>")
    a("<p class='small'>Clip files and full hashes are retained in the "
      "monitoring database and can be produced on request. Hashes were "
      "computed at the moment of capture.</p>")

    a("</body></html>")
    return "".join(r)


def generate(store, out_path: str | Path, days: float | None = None,
             date_from: str | None = None, date_to: str | None = None,
             bark_threshold: float = 0.4, exclude_tags=()) -> Path:
    if date_from:
        t_from = time.mktime(time.strptime(date_from, "%Y-%m-%d"))
        t_to = (time.mktime(time.strptime(date_to, "%Y-%m-%d")) + 86400
                if date_to else time.time())
    else:
        t_to = time.time()
        t_from = t_to - (days or 7) * 86400
    data = gather(store, t_from, t_to, bark_threshold=bark_threshold,
                  exclude_tags=exclude_tags)
    out = Path(out_path).expanduser()
    out.write_text(render_html(data), encoding="utf-8")
    return out
