"""Phase 4 (step 1+2) tests: octave bands, spectral gate, classifier plumbing."""

import math
import time

import numpy as np

from knm import audioio, dsp
from knm.classify import classify_events, resample_to_16k
from knm.events import EventDetector
from knm.storage import Store

FS = 48000


def _sine(freq, seconds, amp=0.1, fs=FS):
    t = np.arange(int(fs * seconds)) / fs
    return amp * np.sin(2 * math.pi * freq * t)


# -- octave filter bank ------------------------------------------------------

def test_bandpass_response():
    sos = dsp.butter_bandpass_sos(707, 1414, FS)  # 1 kHz octave band
    r_centre = dsp.sos_response_db(sos, [1000], FS)[0]
    r_edges = dsp.sos_response_db(sos, [707, 1414], FS)
    r_far = dsp.sos_response_db(sos, [250, 4000], FS)
    assert abs(r_centre) < 0.2
    for r in r_edges:
        assert -4.5 < r < -1.5          # ~-3 dB at band edges
    for r in r_far:
        assert r < -15                  # solid rejection 2 octaves out


def test_octave_bank_isolates_tone():
    bank = dsp.OctaveBank(FS)
    x = _sine(1000, 1)
    e = bank.energies(x)
    i1k = dsp.OCTAVE_CENTRES.index(1000)
    db = 10 * np.log10(e + 1e-30)
    assert np.argmax(e) == i1k
    for i, c in enumerate(dsp.OCTAVE_CENTRES):
        if abs(i - i1k) >= 2:
            assert db[i1k] - db[i] > 15


def test_metrics_processor_band_leq():
    proc = dsp.MetricsProcessor(FS, cal_offset_db=100.0, octave_bands=True)
    seconds = proc.process(_sine(500, 2, amp=0.05))
    m = seconds[1]  # skip settling
    assert m.band_leq is not None and len(m.band_leq) == 8
    i500 = dsp.OCTAVE_CENTRES.index(500)
    assert np.argmax(m.band_leq) == i500
    # band Leq of the dominant band ~ unweighted level + cal
    expected = 10 * math.log10(0.05 ** 2 / 2) + 100.0
    assert abs(m.band_leq[i500] - expected) < 1.0


def test_bark_band_ratio():
    e = np.zeros(8)
    e[dsp.OCTAVE_CENTRES.index(500)] = 9.0
    e[dsp.OCTAVE_CENTRES.index(63)] = 1.0
    assert abs(dsp.bark_band_ratio(e) - 0.9) < 1e-9
    assert dsp.bark_band_ratio(np.zeros(8)) == 0.0


# -- spectral gate in the detector -------------------------------------------

def _bands_db(bark_energy_frac):
    """Band Leq array with given fraction of energy in bark bands."""
    e = np.full(8, (1 - bark_energy_frac) / 4)
    for c in dsp.BARK_BANDS:
        e[dsp.OCTAVE_CENTRES.index(c)] = bark_energy_frac / 4
    for c in [63, 125, 4000, 8000]:
        e[dsp.OCTAVE_CENTRES.index(c)] = (1 - bark_energy_frac) / 4
    return 10 * np.log10(e + 1e-30)


def test_detector_band_gate_blocks_rumble():
    cfg = {"bg_warmup_s": 30, "band_gate_enabled": True,
           "min_bark_band_ratio": 0.5, "abs_min_lafmax_db": 40.0}
    det = EventDetector(cfg)
    ts = 0.0
    for i in range(60):
        det.add_second(ts + i, 30.0, 32.0, band_leq=_bands_db(0.5))
    ts += 60
    # loud but low-frequency (wind/traffic rumble): gated out
    for i in range(5):
        det.add_second(ts + i, 55.0, 62.0, band_leq=_bands_db(0.1))
    assert det._current is None
    # loud and bark-band dominant: triggers, ratio recorded
    for i in range(5, 8):
        det.add_second(ts + i, 55.0, 62.0, band_leq=_bands_db(0.9))
    assert det._current is not None
    ev = None
    i = 8
    while ev is None:
        ev = det.add_second(ts + i, 30.0, 32.0, band_leq=_bands_db(0.5))
        i += 1
    assert ev.n_seconds == 3
    assert ev.bark_band_ratio is not None and ev.bark_band_ratio > 0.85


def test_detector_gate_disabled_by_default():
    det = EventDetector({"bg_warmup_s": 30, "abs_min_lafmax_db": 40.0})
    ts = 0.0
    for i in range(60):
        det.add_second(ts + i, 30.0, 32.0, band_leq=_bands_db(0.5))
    det.add_second(ts + 60, 55.0, 62.0, band_leq=_bands_db(0.1))
    assert det._current is not None  # gate off -> rumble still triggers


def test_second_bands_storage(tmp_path):
    store = Store(tmp_path / "b.sqlite")
    store.write_second_bands(123.0, np.arange(8, dtype=float))
    store.commit()
    row = store.db.execute("SELECT * FROM second_bands").fetchone()
    assert row[0] == 123.0 and row[1] == 0.0 and row[8] == 7.0
    store.close()


# -- classifier plumbing (stub scorer; real model runs on the Mac) -----------

def test_resample_to_16k():
    x = _sine(1000, 1, amp=0.5)
    y = resample_to_16k(x, FS)
    assert abs(len(y) - 16000) <= 1
    # tone survives resampling at roughly the same RMS
    assert abs(np.sqrt(np.mean(y ** 2)) - 0.5 / math.sqrt(2)) < 0.01


def test_bark_class_selection_exact_names(tmp_path):
    """Human 'Whimper' (21) must NOT count as dog; 'Whimper (dog)' (75)
    must. Excerpt from the real yamnet_class_map.csv."""
    from knm.classify import YamnetClassifier

    cmap = tmp_path / "map.csv"
    cmap.write_text(
        "index,mid,display_name\n"
        "21,/m/07qz6j3,Whimper\n"
        "69,/m/0bt9lr,Dog\n"
        "70,/m/05tny_,Bark\n"
        "71,/m/07r_k2n,Yip\n"
        "72,/m/07qf0zm,Howl\n"
        "73,/m/07rc7d9,Bow-wow\n"
        "74,/m/0ghcn6,Growling\n"
        "75,/t/dd00136,Whimper (dog)\n"
        "117,/m/01z5f,\"Canidae, dogs, wolves\"\n"
        "301,/m/0k4j,Car\n"
        "340,/m/01yg9g,Lawn mower\n"
    )
    idx = YamnetClassifier._bark_indices(cmap)
    assert idx == [69, 70, 71, 72, 73, 74, 75, 117]
    assert 21 not in idx and 301 not in idx


def _mk_event_with_clip(store, sid, tmp_path, name, start, loud):
    class Ev:
        start_ts, end_ts, n_seconds = start, start + 3, 3
        lafmax, laeq, background_db = 60.0, 55.0, 30.0

    eid = store.write_event(sid, Ev)
    clip = tmp_path / f"{name}.wav"
    w = audioio.AudioWriter(clip, FS)
    w.write(_sine(800 if loud else 100, 1, amp=0.3 if loud else 0.01))
    w.close()
    store.attach_clip([eid], str(clip), start, audioio.sha256_file(clip))
    return eid


def test_group_indices_from_class_map(tmp_path):
    from knm.classify import YamnetClassifier

    cmap = tmp_path / "gm.csv"
    cmap.write_text(
        "index,mid,display_name\n"
        "70,/m/05tny_,Bark\n"
        "106,/m/015p6,Bird\n"
        "329,/m/0k5j,Aircraft\n"
        "277,/m/03m9d0z,Wind\n"
        "283,/m/06mb1,Rain\n"
        "301,/m/0k4j,Car\n"
        "0,/m/09x0r,Speech\n"
    )
    gi = YamnetClassifier._group_indices(cmap)
    assert gi["dog"] == [70]
    assert gi["bird"] == [106]
    assert gi["aircraft"] == [329]
    assert gi["wind"] == [277]
    assert gi["rain"] == [283]
    assert gi["vehicle"] == [301]
    assert gi["human"] == [0]


def test_classify_with_dict_scorer_cotags_and_peak(tmp_path):
    """Full-analysis scorer: co-tags applied, peak attribution stored."""
    from knm.classify import classify_events

    store = Store(tmp_path / "ca.sqlite")
    sid = store.start_session("p")
    now = time.time()
    e1 = _mk_event_with_clip(store, sid, tmp_path, "a", now - 100, True)
    e2 = _mk_event_with_clip(store, sid, tmp_path, "b", now - 50, False)

    def analyzer(x, fs):
        loud = float(np.max(np.abs(x))) > 0.1
        if loud:  # bark with a plane over the top
            return {"bark": 0.8,
                    "groups": {"dog": 0.8, "aircraft": 0.7, "bird": 0.2},
                    "peak_class": "aircraft", "peak_class_score": 0.7}
        return {"bark": 0.1, "groups": {"dog": 0.1, "bird": 0.9},
                "peak_class": "bird", "peak_class_score": 0.9}

    res = classify_events(store, {}, days=1, threshold=0.4, auto_tag=True,
                          scorer=analyzer)
    assert res["scored"] == 2
    assert res["co_tagged"] >= 2
    row = store.db.execute(
        "SELECT bark_score, peak_class, peak_class_score, class_scores"
        " FROM events WHERE id=?", (e1,)).fetchone()
    assert row[0] == 0.8 and row[1] == "aircraft" and row[2] == 0.7
    assert "aircraft" in row[3]
    # e1: bark auto-tag + aircraft co-tag (bird at 0.2 below cotag thr)
    assert store.event_tags(e1) == ["aircraft", "bark"]
    # e2: bird co-tag only, no bark
    assert store.event_tags(e2) == ["bird"]
    store.close()


def test_classify_events_with_stub(tmp_path):
    store = Store(tmp_path / "c.sqlite")
    sid = store.start_session("p")
    now = time.time()
    e_bark = _mk_event_with_clip(store, sid, tmp_path, "bark", now - 100, True)
    e_quiet = _mk_event_with_clip(store, sid, tmp_path, "quiet", now - 50, False)

    def stub_scorer(x, fs):
        # pretend louder clips are barks
        return 0.9 if float(np.max(np.abs(x))) > 0.1 else 0.05

    res = classify_events(store, {}, days=1, threshold=0.4, auto_tag=True,
                          scorer=stub_scorer)
    assert res["scored"] == 2 and res["auto_tagged"] == 1
    rows = dict(store.db.execute(
        "SELECT id, bark_score FROM events").fetchall())
    assert rows[e_bark] == 0.9 and rows[e_quiet] == 0.05
    assert store.event_tags(e_bark) == ["bark"]
    assert store.event_tags(e_quiet) == []
    # second run: nothing left to score unless --rescore
    res2 = classify_events(store, {}, days=1, scorer=stub_scorer)
    assert res2["scored"] == 0
    res3 = classify_events(store, {}, days=1, rescore=True,
                           scorer=stub_scorer)
    assert res3["scored"] == 2
    store.close()
