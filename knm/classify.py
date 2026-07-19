"""Event clip classification with YAMNet (AudioSet).

Two-stage detection: the level trigger finds loud events; this module
decides whether each event's audio clip contains dog vocalisation, writing
a `bark_score` (0-1) to the event and optionally auto-tagging 'bark'.

Backends tried in order: ai-edge-litert, tflite-runtime, tensorflow (lite).
Model files (see README):
  yamnet.tflite           - classification tflite model (input 15600 samples
                            @ 16 kHz, output 521 class scores per call)
  yamnet_class_map.csv    - AudioSet class names, one per output index

Nothing here runs in the capture path; classification is offline via
`knm classify`.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import numpy as np

from . import audioio

log = logging.getLogger("knm.classify")

DEFAULTS = {
    "model_path": "~/.knm/models/yamnet.tflite",
    "class_map_path": "~/.knm/models/yamnet_class_map.csv",
    "threshold": 0.4,
}

MODEL_SAMPLE_RATE = 16000
FRAME_SAMPLES = 15600          # 0.975 s, fixed input of the tflite model
HOP_SAMPLES = FRAME_SAMPLES // 2

# AudioSet classes counted as dog vocalisation — exact display names from
# yamnet_class_map.csv (indices 69-75, 117 in the current map). Exact
# matching matters: a keyword match on "whimper" would wrongly include the
# *human* "Whimper" class (index 21).
BARK_CLASS_NAMES = {
    "dog", "bark", "yip", "howl", "bow-wow", "growling", "whimper (dog)",
    "canidae, dogs, wolves",
}

# Other sound groups scored alongside barking (exact AudioSet names).
# Used for (a) co-tagging events so "bark + aircraft" is visible, and
# (b) attributing the *loudest moment* of a clip to a source so that
# LAFmax-based claims can be made conservatively.
CLASS_GROUPS: dict[str, set[str]] = {
    "dog": BARK_CLASS_NAMES,
    "bird": {
        "bird", "bird vocalization, bird call, bird song", "chirp, tweet",
        "squawk", "pigeon, dove", "coo", "crow", "caw", "owl", "hoot",
        "bird flight, flapping wings", "chicken, rooster", "fowl",
        "duck", "quack", "goose", "honk",
    },
    "aircraft": {
        "aircraft", "aircraft engine", "jet engine",
        "propeller, airscrew", "helicopter",
        "fixed-wing aircraft, airplane",
    },
    "wind": {"wind", "rustling leaves", "wind noise (microphone)"},
    "vehicle": {
        "vehicle", "car", "motor vehicle (road)", "truck", "bus",
        "motorcycle", "traffic noise, roadway noise", "car passing by",
        "engine", "train", "rail transport",
        "lawn mower", "chainsaw",
    },
    "human": {
        "speech", "conversation", "shout", "yell", "laughter",
        "child speech, kid speaking", "children playing",
        "children shouting", "crying, sobbing",
    },
    "rain": {"rain", "raindrop", "rain on surface", "thunder",
             "thunderstorm"},
}

# group -> tag applied when the group's score clears the co-tag threshold
# ('dog' is handled by the bark threshold; 'human' maps to existing tag)
COTAG_NAMES = {"bird": "bird", "aircraft": "aircraft", "wind": "wind",
               "vehicle": "vehicle", "human": "person", "rain": "rain"}


class ClassifierUnavailable(RuntimeError):
    pass


KAGGLE_MODEL = "google/yamnet/tfLite/classification-tflite"
CLASS_MAP_URL = ("https://raw.githubusercontent.com/tensorflow/models/"
                 "master/research/audioset/yamnet/yamnet_class_map.csv")


def fetch_model(cfg: dict | None = None) -> dict:
    """Download the YAMNet tflite model (via kagglehub, anonymous for
    public models) and the class map, into the configured paths."""
    import shutil
    import urllib.request

    c = {**DEFAULTS, **(cfg or {})}
    model_dst = Path(str(c["model_path"])).expanduser()
    cmap_dst = Path(str(c["class_map_path"])).expanduser()
    model_dst.parent.mkdir(parents=True, exist_ok=True)

    try:
        import kagglehub  # type: ignore
    except ImportError:
        raise ClassifierUnavailable(
            "kagglehub not installed — pip install kagglehub")
    src_dir = Path(kagglehub.model_download(KAGGLE_MODEL))
    tflites = sorted(src_dir.rglob("*.tflite"))
    if not tflites:
        raise ClassifierUnavailable(
            f"no .tflite found in kagglehub download at {src_dir}")
    shutil.copyfile(tflites[0], model_dst)

    with urllib.request.urlopen(CLASS_MAP_URL, timeout=30) as r:
        cmap_dst.write_bytes(r.read())

    # sanity checks
    if model_dst.stat().st_size < 1_000_000:
        raise ClassifierUnavailable(
            f"model file suspiciously small ({model_dst.stat().st_size} B)")
    idx = YamnetClassifier._bark_indices(cmap_dst)
    if not idx:
        raise ClassifierUnavailable("class map has no dog classes — "
                                    "download may be corrupt")
    return {"model": str(model_dst), "class_map": str(cmap_dst),
            "model_bytes": model_dst.stat().st_size, "bark_classes": idx}


def _load_interpreter(model_path: Path):
    try:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore
        return Interpreter(model_path=str(model_path))
    except ImportError:
        pass
    try:
        from tflite_runtime.interpreter import Interpreter  # type: ignore
        return Interpreter(model_path=str(model_path))
    except ImportError:
        pass
    try:
        import tensorflow as tf  # type: ignore
        return tf.lite.Interpreter(model_path=str(model_path))
    except ImportError:
        raise ClassifierUnavailable(
            "no tflite backend found — pip install ai-edge-litert"
            " (or tensorflow)")


def resample_to_16k(x: np.ndarray, fs: int) -> np.ndarray:
    """Linear resample to 16 kHz (adequate for classification purposes)."""
    if fs == MODEL_SAMPLE_RATE:
        return x.astype(np.float32)
    n_out = int(len(x) * MODEL_SAMPLE_RATE / fs)
    t_in = np.arange(len(x)) / fs
    t_out = np.arange(n_out) / MODEL_SAMPLE_RATE
    return np.interp(t_out, t_in, x).astype(np.float32)


class YamnetClassifier:
    """Scores audio for dog vocalisation. score() returns max frame score
    summed over bark-related classes, in [0, 1]."""

    PEAK_MIN_SCORE = 0.2  # below this the peak frame is 'uncertain' (None)

    def __init__(self, cfg: dict | None = None):
        c = {**DEFAULTS, **(cfg or {})}
        model = Path(str(c["model_path"])).expanduser()
        cmap = Path(str(c["class_map_path"])).expanduser()
        if not model.exists() or not cmap.exists():
            raise ClassifierUnavailable(
                f"model files missing ({model}, {cmap}) — see README for"
                " download instructions")
        self.interp = _load_interpreter(model)
        self.interp.allocate_tensors()
        self._in = self.interp.get_input_details()[0]
        self._out = self.interp.get_output_details()[0]
        self.group_idx = self._group_indices(cmap)
        self.bark_idx = self.group_idx["dog"]
        if not self.bark_idx:
            raise ClassifierUnavailable("no dog-related classes in class map")

    @staticmethod
    def _bark_indices(cmap: Path) -> list[int]:
        return YamnetClassifier._group_indices(cmap)["dog"]

    @staticmethod
    def _group_indices(cmap: Path) -> dict[str, list[int]]:
        idx: dict[str, list[int]] = {g: [] for g in CLASS_GROUPS}
        with open(cmap, newline="") as f:
            for row in csv.DictReader(f):
                name = row.get("display_name", "").strip().lower()
                for g, names in CLASS_GROUPS.items():
                    if name in names:
                        idx[g].append(int(row["index"]))
        return idx

    def _frame_scores(self, frame: np.ndarray) -> dict[str, float]:
        self.interp.set_tensor(
            self._in["index"], frame.reshape(self._in["shape"]))
        self.interp.invoke()
        scores = self.interp.get_tensor(self._out["index"]).flatten()
        return {g: float(np.clip(np.sum(scores[ix]), 0.0, 1.0))
                for g, ix in self.group_idx.items() if ix}

    def _prep(self, x: np.ndarray, fs: int) -> np.ndarray:
        x16 = resample_to_16k(np.asarray(x, dtype=np.float64), fs)
        peak = float(np.max(np.abs(x16))) or 1.0
        if peak < 0.05:  # normalise quiet clips
            x16 = x16 * (0.5 / peak)
        if len(x16) < FRAME_SAMPLES:
            x16 = np.pad(x16, (0, FRAME_SAMPLES - len(x16)))
        return x16

    def analyze(self, x: np.ndarray, fs: int) -> dict:
        """Full analysis: per-group max scores over all frames, plus the
        source attribution of the loudest frame (which is what drives the
        event's LAFmax)."""
        x16 = self._prep(x, fs)
        best: dict[str, float] = {}
        loudest_rms, loudest_scores = -1.0, None
        for start in range(0, len(x16) - FRAME_SAMPLES + 1, HOP_SAMPLES):
            frame = x16[start:start + FRAME_SAMPLES]
            fscores = self._frame_scores(frame)
            for g, s in fscores.items():
                best[g] = max(best.get(g, 0.0), s)
            rms = float(np.sqrt(np.mean(frame * frame)))
            if rms > loudest_rms:
                loudest_rms, loudest_scores = rms, fscores
        peak_class, peak_score = None, None
        if loudest_scores:
            g = max(loudest_scores, key=loudest_scores.get)
            if loudest_scores[g] >= self.PEAK_MIN_SCORE:
                peak_class, peak_score = g, round(loudest_scores[g], 3)
        return {"bark": best.get("dog", 0.0),
                "groups": {g: round(s, 3) for g, s in best.items()},
                "peak_class": peak_class, "peak_class_score": peak_score}

    def score(self, x: np.ndarray, fs: int) -> float:
        return self.analyze(x, fs)["bark"]


def classify_events(store, cfg: dict | None, days: float,
                    threshold: float | None = None, auto_tag: bool = False,
                    rescore: bool = False, scorer=None,
                    exclude_tags=()) -> dict:
    exclude_tags = {t.strip().lower() for t in exclude_tags}
    """Score unscored events with clips. `scorer(x, fs) -> float` may be
    injected (tests); otherwise a YamnetClassifier is built from config."""
    import json as _json
    import time as _t

    c = {**DEFAULTS, **(cfg or {})}
    thr = threshold if threshold is not None else float(c["threshold"])
    cotag_thr = float(c.get("cotag_threshold", 0.5))
    cotag_enabled = bool(c.get("cotag", True))
    if scorer is None:
        clf = YamnetClassifier(cfg)
        scorer = clf.analyze

    t0 = _t.time() - days * 86400
    q = ("SELECT id, clip_path FROM events WHERE start_utc>=? AND"
         " clip_path IS NOT NULL AND redacted=0")
    if not rescore:
        q += " AND bark_score IS NULL"
    rows = store.db.execute(q, (t0,)).fetchall()
    done, tagged, cotagged, failed = 0, 0, 0, 0
    for eid, clip in rows:
        try:
            x, fs = audioio.read_audio(clip)
        except Exception as e:  # noqa: BLE001
            log.warning("event %d: cannot read clip (%s)", eid, e)
            failed += 1
            continue
        result = scorer(x, fs)
        # scorer may return a bare bark score (tests/simple scorers) or
        # the full analysis dict
        if isinstance(result, dict):
            score = float(result["bark"])
            store.set_event_analysis(
                eid, _json.dumps(result.get("groups", {})),
                result.get("peak_class"), result.get("peak_class_score"))
            if cotag_enabled:
                for g, s in (result.get("groups") or {}).items():
                    tag = COTAG_NAMES.get(g)
                    if tag and s >= cotag_thr:
                        store.tag_event(eid, tag)
                        cotagged += 1
        else:
            score = float(result)
        store.set_bark_score(eid, round(score, 3))
        done += 1
        if auto_tag and score >= thr:
            # never auto-tag 'bark' onto excluded events (e.g. own dog)
            if exclude_tags and set(store.event_tags(eid)) & exclude_tags:
                continue
            store.tag_event(eid, "bark")
            tagged += 1
    return {"scored": done, "auto_tagged": tagged, "co_tagged": cotagged,
            "failed": failed, "threshold": thr}
