"""Tuning analysis tests with a seeded, known-answer dataset."""

import time

import numpy as np

from knm import tune
from knm.storage import Store


def seed(store, sid, n_pos=30, n_neg=30, n_unl=10):
    """Barks score high (0.7-0.95) with high band ratio; non-barks score
    low (0.05-0.35) with low ratio; a couple of stragglers overlap."""
    now = time.time()
    rng = np.random.default_rng(2)
    eid = []
    total = n_pos + n_neg + n_unl
    for i in range(total):
        class Ev:
            start_ts = now - 1000 - i * 30
            end_ts = start_ts + 4
            n_seconds = 4
            lafmax, laeq, background_db = 55.0, 50.0, 30.0
            bark_band_ratio = None
        e = store.write_event(sid, Ev)
        eid.append(e)
        if i < n_pos:  # bark
            score = float(rng.uniform(0.7, 0.95)) if i > 1 \
                else float(rng.uniform(0.3, 0.45))  # two hard barks
            ratio = float(rng.uniform(0.6, 0.9))
            store.tag_event(e, "bark" if i % 5 else "howl")
        elif i < n_pos + n_neg:  # labelled non-bark
            score = float(rng.uniform(0.05, 0.35))
            ratio = float(rng.uniform(0.1, 0.45))
            store.tag_event(e, "vehicle" if i % 2 else "person")
        else:  # unlabelled
            score = float(rng.uniform(0.0, 1.0))
            ratio = float(rng.uniform(0.1, 0.9))
        store.set_bark_score(e, round(score, 3))
        store.db.execute("UPDATE events SET bark_band_ratio=? WHERE id=?",
                         (round(ratio, 3), e))
    store.commit()
    return eid


def test_sweep_and_auc_basic():
    pos = [0.9, 0.8, 0.85, 0.7]
    neg = [0.1, 0.2, 0.3]
    rows = tune.sweep(pos, neg, thresholds=[0.5])
    r = rows[0]
    assert r["tp"] == 4 and r["fp"] == 0 and r["fn"] == 0 and r["tn"] == 3
    assert r["precision"] == 1.0 and r["recall"] == 1.0 and r["f1"] == 1.0
    assert tune.auc(pos, neg) == 1.0
    assert tune.auc([0.5], [0.5]) == 0.5


def test_pick_thresholds_prefers_high_precision_option():
    pos = [0.9] * 18 + [0.4, 0.45]     # 90% of barks score high
    neg = [0.1] * 19 + [0.6]           # one confusable non-bark
    rows = tune.sweep(pos, neg)
    picks = tune.pick_thresholds(rows)
    assert picks["best_f1"]["f1"] > 0.9
    hp = picks["high_precision"]
    assert hp is not None and hp["precision"] >= 0.95


def test_ratio_gate_analysis():
    pos = list(np.linspace(0.55, 0.9, 40))
    neg = list(np.linspace(0.05, 0.4, 40))
    g = tune.ratio_gate_analysis(pos, neg)
    assert g["worthwhile"] is True
    assert g["non_barks_rejected_pct"] == 100.0
    assert g["barks_lost_pct"] <= 5.5
    assert tune.ratio_gate_analysis([0.5] * 5, [0.2] * 5) is None  # too few


def test_analyse_end_to_end(tmp_path):
    store = Store(tmp_path / "t.sqlite")
    sid = store.start_session("p")
    seed(store, sid)
    res = tune.analyse(store, days=7)
    c = res["counts"]
    assert c["labelled_positive"] == 30
    assert c["labelled_negative"] == 30
    assert c["unlabelled"] == 10
    cl = res["classifier"]
    assert cl is not None and cl["auc"] > 0.9
    rec = cl["recommended"]
    assert 0.3 <= rec["best_f1"]["threshold"] <= 0.7
    assert res["spectral_gate"]["worthwhile"] is True
    assert "unlabelled_estimate" in res
    report = tune.format_report(res)
    assert "Suggested config" in report
    assert "threshold" in report
    # howl counts as positive by default; excluding it moves 6 events
    res2 = tune.analyse(store, days=7, positive_tags=("bark",))
    assert res2["counts"]["labelled_positive"] == 24
    assert res2["counts"]["labelled_negative"] == 36
    store.close()


def test_analyse_handles_no_labels(tmp_path):
    store = Store(tmp_path / "e.sqlite")
    sid = store.start_session("p")
    res = tune.analyse(store, days=7)
    assert res["classifier"] is None
    report = tune.format_report(res)
    assert "no classifier analysis possible" in report
    store.close()
