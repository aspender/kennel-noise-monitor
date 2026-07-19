"""Threshold tuning analysis: compare classifier scores and spectral
ratios against human tags, and recommend config values.

Ground truth comes from the tag system (dashboard / labelling game):
an event is a positive if it carries any of the --positive-tags
(default: bark, howl); a negative if it is tagged but carries none of
them. Untagged events are excluded from metrics but reported.

Run: knm tune [--days N] [--positive-tags bark,howl] [--json out.json]
"""

from __future__ import annotations

import json
import math
import time

import numpy as np

DEFAULT_POSITIVE_TAGS = ("bark", "howl")


# ---------------------------------------------------------------------------
# data loading
# ---------------------------------------------------------------------------

def load_labelled(store, days: float, positive_tags,
                  exclude_tags=()) -> dict:
    """Returns arrays for labelled events and counts for the rest.

    Events carrying an exclude tag (e.g. the household's own dog) are set
    aside entirely: they ARE dog vocalisation acoustically, so using them
    as negatives would poison classifier tuning, but they are not kennel
    noise so they must not count as positives either.
    """
    t0 = time.time() - days * 86400
    exclude_tags = {t.strip().lower() for t in exclude_tags}
    rows = store.db.execute(
        "SELECT e.id, e.lafmax, e.bark_score, e.bark_band_ratio,"
        " GROUP_CONCAT(t.name) AS tags"
        " FROM events e"
        " LEFT JOIN event_tags et ON et.event_id=e.id"
        " LEFT JOIN tags t ON t.id=et.tag_id"
        " WHERE e.start_utc>=? AND e.redacted=0"
        " GROUP BY e.id", (t0,)).fetchall()
    pos, neg, unlabelled, excluded = [], [], [], []
    for r in rows:
        tags = set((r[4] or "").split(",")) - {""}
        rec = {"id": r[0], "lafmax": r[1], "score": r[2], "ratio": r[3],
               "tags": sorted(tags)}
        if tags & exclude_tags:
            excluded.append(rec)
        elif not tags:
            unlabelled.append(rec)
        elif tags & set(positive_tags):
            pos.append(rec)
        else:
            neg.append(rec)
    return {"positive": pos, "negative": neg, "unlabelled": unlabelled,
            "excluded": excluded}


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def sweep(pos_scores, neg_scores, thresholds=None) -> list[dict]:
    """Precision/recall/F1 at each threshold (predict-positive if
    score >= threshold)."""
    if thresholds is None:
        thresholds = [round(t, 2) for t in np.arange(0.05, 1.0, 0.05)]
    pos = np.asarray(pos_scores, dtype=float)
    neg = np.asarray(neg_scores, dtype=float)
    out = []
    for t in thresholds:
        tp = int(np.sum(pos >= t))
        fn = len(pos) - tp
        fp = int(np.sum(neg >= t))
        tn = len(neg) - fp
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = (2 * precision * recall / (precision + recall)
              if precision and recall and precision + recall > 0 else 0.0)
        out.append({"threshold": t, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                    "precision": precision, "recall": recall, "f1": f1,
                    "accuracy": (tp + tn) / (len(pos) + len(neg))
                    if len(pos) + len(neg) else None})
    return out


def auc(pos_scores, neg_scores) -> float | None:
    """Rank-based AUC (Mann-Whitney): P(random bark scores > random
    non-bark). 0.5 = useless, 1.0 = perfect separation."""
    pos = np.asarray(pos_scores, dtype=float)
    neg = np.asarray(neg_scores, dtype=float)
    if len(pos) == 0 or len(neg) == 0:
        return None
    wins = 0.0
    for p in pos:
        wins += np.sum(p > neg) + 0.5 * np.sum(p == neg)
    return float(wins / (len(pos) * len(neg)))


def pick_thresholds(rows: list[dict]) -> dict:
    """Best-F1 threshold plus a high-precision option for auto-tagging."""
    scored = [r for r in rows if r["precision"] is not None
              and r["recall"] is not None]
    if not scored:
        return {}
    best_f1 = max(scored, key=lambda r: r["f1"])
    high_p = [r for r in scored if r["precision"] >= 0.95]
    high_precision = max(high_p, key=lambda r: r["recall"]) if high_p else None
    return {"best_f1": best_f1, "high_precision": high_precision}


def ratio_gate_analysis(pos_ratios, neg_ratios) -> dict | None:
    """Would the spectral gate help? Candidate gate = 5th percentile of
    bark ratios (loses ~5% of barks); report what it rejects."""
    pos = np.asarray([r for r in pos_ratios if r is not None], dtype=float)
    neg = np.asarray([r for r in neg_ratios if r is not None], dtype=float)
    if len(pos) < 10:
        return None
    gate = float(np.percentile(pos, 5))
    result = {
        "candidate_gate": round(gate, 3),
        "bark_ratio_p5": round(gate, 3),
        "bark_ratio_median": round(float(np.median(pos)), 3),
        "barks_lost_pct": round(100 * float(np.mean(pos < gate)), 1),
        "auc": auc(pos, neg) if len(neg) else None,
    }
    if len(neg):
        result["non_barks_rejected_pct"] = round(
            100 * float(np.mean(neg < gate)), 1)
        result["non_bark_ratio_median"] = round(float(np.median(neg)), 3)
        # generous loss allowance: with small samples the 5th-percentile
        # gate can only land on whole events (e.g. 2/30 = 6.7%)
        result["worthwhile"] = bool(
            result["non_barks_rejected_pct"] >= 30
            and result["barks_lost_pct"] <= 8.0)
    else:
        result["worthwhile"] = False
    return result


def hist_text(values, lo=0.0, hi=1.0, bins=20, width=40) -> list[str]:
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if len(values) == 0:
        return ["  (no data)"]
    counts, edges = np.histogram(values, bins=bins, range=(lo, hi))
    peak = counts.max() or 1
    out = []
    for c, e in zip(counts, edges):
        bar = "#" * int(round(width * c / peak))
        out.append(f"  {e:4.2f} |{bar:<{width}} {c}")
    return out


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def analyse(store, days: float,
            positive_tags=DEFAULT_POSITIVE_TAGS,
            exclude_tags=()) -> dict:
    data = load_labelled(store, days, positive_tags, exclude_tags)
    pos, neg, unl = data["positive"], data["negative"], data["unlabelled"]
    pos_s = [e["score"] for e in pos if e["score"] is not None]
    neg_s = [e["score"] for e in neg if e["score"] is not None]
    res = {
        "days": days,
        "positive_tags": list(positive_tags),
        "exclude_tags": sorted({t.strip().lower() for t in exclude_tags}),
        "counts": {
            "labelled_positive": len(pos),
            "labelled_negative": len(neg),
            "unlabelled": len(unl),
            "excluded": len(data["excluded"]),
            "positive_with_score": len(pos_s),
            "negative_with_score": len(neg_s),
        },
        "classifier": None,
        "spectral_gate": ratio_gate_analysis(
            [e["ratio"] for e in pos], [e["ratio"] for e in neg]),
    }
    if pos_s and neg_s:
        rows = sweep(pos_s, neg_s)
        picks = pick_thresholds(rows)
        res["classifier"] = {
            "auc": auc(pos_s, neg_s),
            "sweep": rows,
            "recommended": picks,
            "pos_hist": hist_text(pos_s),
            "neg_hist": hist_text(neg_s),
        }
    # estimate bark share of the unlabelled backlog using best threshold
    if res["classifier"] and res["classifier"]["recommended"]:
        thr = res["classifier"]["recommended"]["best_f1"]["threshold"]
        unl_s = [e["score"] for e in unl if e["score"] is not None]
        if unl_s:
            frac = float(np.mean(np.asarray(unl_s) >= thr))
            res["unlabelled_estimate"] = {
                "with_score": len(unl_s),
                "est_bark_fraction": round(frac, 3),
            }
    return res


def format_report(res: dict) -> str:
    L = []
    c = res["counts"]
    L.append("=== Threshold tuning analysis "
             f"(last {res['days']:g} days) ===")
    L.append(f"labelled: {c['labelled_positive']} dog "
             f"({'/'.join(res['positive_tags'])}), "
             f"{c['labelled_negative']} non-dog, "
             f"{c['unlabelled']} unlabelled"
             + (f", {c['excluded']} excluded"
                f" ({'/'.join(res['exclude_tags'])} — own dog, set aside"
                " from both classes)" if c.get("excluded") else ""))
    if c["labelled_positive"] + c["labelled_negative"] < 30:
        L.append("⚠ fewer than 30 labelled events — treat everything below"
                 " as provisional; keep labelling (the /label game).")
    cl = res["classifier"]
    if cl is None:
        L.append("\nno classifier analysis possible — need scored events in"
                 " BOTH classes (run `knm classify`, label some events).")
    else:
        L.append(f"\n--- Classifier (bark_score) ---")
        L.append(f"AUC: {cl['auc']:.3f}  "
                 f"(0.5 = useless, >0.9 = strong separation)")
        L.append("\nscore distribution — dog events:")
        L.extend(cl["pos_hist"])
        L.append("score distribution — non-dog events:")
        L.extend(cl["neg_hist"])
        L.append("\n thr   prec   recall  F1     (tp/fp/fn/tn)")
        for r in cl["sweep"]:
            if r["precision"] is None:
                continue
            L.append(f" {r['threshold']:.2f}  "
                     f"{r['precision']:.3f}  {r['recall']:.3f}  "
                     f"{r['f1']:.3f}  "
                     f"({r['tp']}/{r['fp']}/{r['fn']}/{r['tn']})")
        rec = cl["recommended"]
        if rec:
            b = rec["best_f1"]
            L.append(f"\nbest F1: threshold {b['threshold']:.2f} "
                     f"(precision {b['precision']:.2f}, "
                     f"recall {b['recall']:.2f})")
            h = rec.get("high_precision")
            if h:
                L.append(f"high-precision (for --auto-tag): threshold "
                         f"{h['threshold']:.2f} (precision "
                         f"{h['precision']:.2f}, recall {h['recall']:.2f})")
    g = res["spectral_gate"]
    L.append("\n--- Spectral gate (bark_band_ratio) ---")
    if g is None:
        L.append("not enough ratio data (need >=10 labelled dog events"
                 " with band data).")
    else:
        L.append(f"dog events: median ratio {g['bark_ratio_median']}, "
                 f"5th percentile {g['bark_ratio_p5']}")
        if "non_bark_ratio_median" in g:
            L.append(f"non-dog events: median ratio "
                     f"{g['non_bark_ratio_median']}; gate at "
                     f"{g['candidate_gate']} would reject "
                     f"{g['non_barks_rejected_pct']}% of them while losing "
                     f"{g['barks_lost_pct']}% of dog events")
        L.append("verdict: " + (
            "worth enabling" if g["worthwhile"] else
            "NOT worth enabling (little rejection benefit — the classifier"
            " separates better; leave band_gate_enabled: false)"))
    ue = res.get("unlabelled_estimate")
    if ue:
        L.append(f"\n--- Backlog estimate ---")
        L.append(f"of {ue['with_score']} scored unlabelled events, "
                 f"~{100*ue['est_bark_fraction']:.0f}% look like dog"
                 " vocalisation at the best-F1 threshold")
    # config snippet
    if cl and cl["recommended"]:
        b = cl["recommended"]["best_f1"]
        h = cl["recommended"].get("high_precision")
        L.append("\n--- Suggested config (~/.knm/config.yaml) ---")
        L.append("classifier:")
        L.append(f"  threshold: {(h or b)['threshold']:.2f}"
                 f"   # {'high-precision' if h else 'best-F1'} for auto-tag")
        if g and g["worthwhile"]:
            L.append("events:")
            L.append("  band_gate_enabled: true")
            L.append(f"  min_bark_band_ratio: {g['candidate_gate']}")
    return "\n".join(L)
