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

# AudioSet classes counted as dog vocalisation (matched case-insensitively
# against the class map names)
BARK_CLASS_KEYWORDS = (
    "dog", "bark", "howl", "bow-wow", "growling", "whimper", "yip",
)


class ClassifierUnavailable(RuntimeError):
    pass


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
        self.bark_idx = self._bark_indices(cmap)
        if not self.bark_idx:
            raise ClassifierUnavailable("no dog-related classes in class map")

    @staticmethod
    def _bark_indices(cmap: Path) -> list[int]:
        idx = []
        with open(cmap, newline="") as f:
            for row in csv.DictReader(f):
                name = row.get("display_name", "").lower()
                if any(k in name for k in BARK_CLASS_KEYWORDS):
                    idx.append(int(row["index"]))
        return idx

    def _score_frame(self, frame: np.ndarray) -> float:
        self.interp.set_tensor(
            self._in["index"], frame.reshape(self._in["shape"]))
        self.interp.invoke()
        scores = self.interp.get_tensor(self._out["index"]).flatten()
        return float(np.clip(np.sum(scores[self.bark_idx]), 0.0, 1.0))

    def score(self, x: np.ndarray, fs: int) -> float:
        x16 = resample_to_16k(np.asarray(x, dtype=np.float64), fs)
        # normalise quiet clips so the model sees a sensible level
        peak = float(np.max(np.abs(x16))) or 1.0
        if peak < 0.05:
            x16 = x16 * (0.5 / peak)
        if len(x16) < FRAME_SAMPLES:
            x16 = np.pad(x16, (0, FRAME_SAMPLES - len(x16)))
        best = 0.0
        for start in range(0, len(x16) - FRAME_SAMPLES + 1, HOP_SAMPLES):
            best = max(best, self._score_frame(
                x16[start:start + FRAME_SAMPLES]))
        return best


def classify_events(store, cfg: dict | None, days: float,
                    threshold: float | None = None, auto_tag: bool = False,
                    rescore: bool = False, scorer=None) -> dict:
    """Score unscored events with clips. `scorer(x, fs) -> float` may be
    injected (tests); otherwise a YamnetClassifier is built from config."""
    c = {**DEFAULTS, **(cfg or {})}
    thr = threshold if threshold is not None else float(c["threshold"])
    if scorer is None:
        clf = YamnetClassifier(cfg)
        scorer = clf.score
    import time as _t

    t0 = _t.time() - days * 86400
    q = ("SELECT id, clip_path FROM events WHERE start_utc>=? AND"
         " clip_path IS NOT NULL AND redacted=0")
    if not rescore:
        q += " AND bark_score IS NULL"
    rows = store.db.execute(q, (t0,)).fetchall()
    done, tagged, failed = 0, 0, 0
    for eid, clip in rows:
        try:
            x, fs = audioio.read_audio(clip)
        except Exception as e:  # noqa: BLE001
            log.warning("event %d: cannot read clip (%s)", eid, e)
            failed += 1
            continue
        score = scorer(x, fs)
        store.set_bark_score(eid, round(score, 3))
        done += 1
        if auto_tag and score >= thr:
            store.tag_event(eid, "bark")
            tagged += 1
    return {"scored": done, "auto_tagged": tagged, "failed": failed,
            "threshold": thr}
