"""Weather integration (Open-Meteo, free, keyless).

A background thread polls current conditions every 15 minutes and stores
them; intervals whose weather exceeds thresholds are flagged excluded for
assessment (data is kept, just flagged). `backfill()` fills history from
the Open-Meteo archive API.

Croft Farm / Wheathampstead default coordinates are set in config.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.parse
import urllib.request

log = logging.getLogger("knm.weather")

DEFAULTS = {
    "enabled": True,
    "latitude": 51.8169,
    "longitude": -0.3141,
    "poll_s": 900,
    "max_wind_ms": 5.0,       # ProPG: exclude high wind
    "max_precip_mm": 0.0,     # any rain excludes
}

CURRENT_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def parse_current(payload: dict) -> dict:
    c = payload["current"]
    return {
        "ts_utc": time.time(),
        "temperature_c": c.get("temperature_2m"),
        "wind_ms": c.get("wind_speed_10m"),
        "wind_dir_deg": c.get("wind_direction_10m"),
        "precip_mm": c.get("precipitation"),
    }


def parse_hourly(payload: dict) -> list[dict]:
    h = payload["hourly"]
    out = []
    for i, t in enumerate(h["time"]):
        # archive times are ISO in UTC when timezone=UTC requested
        ts = time.mktime(time.strptime(t, "%Y-%m-%dT%H:%M")) - time.timezone
        out.append({
            "ts_utc": ts,
            "temperature_c": h["temperature_2m"][i],
            "wind_ms": h["wind_speed_10m"][i],
            "wind_dir_deg": h["wind_direction_10m"][i],
            "precip_mm": h["precipitation"][i],
        })
    return out


def _fetch_json(url: str, params: dict, timeout: float = 20.0) -> dict:
    q = urllib.parse.urlencode(params)
    with urllib.request.urlopen(f"{url}?{q}", timeout=timeout) as r:
        return json.load(r)


def fetch_current(cfg: dict) -> dict:
    payload = _fetch_json(CURRENT_URL, {
        "latitude": cfg["latitude"], "longitude": cfg["longitude"],
        "current": "temperature_2m,precipitation,wind_speed_10m,"
                   "wind_direction_10m",
        "wind_speed_unit": "ms", "timezone": "UTC",
    })
    return parse_current(payload)


def fetch_archive(cfg: dict, start_date: str, end_date: str) -> list[dict]:
    payload = _fetch_json(ARCHIVE_URL, {
        "latitude": cfg["latitude"], "longitude": cfg["longitude"],
        "hourly": "temperature_2m,precipitation,wind_speed_10m,"
                  "wind_direction_10m",
        "wind_speed_unit": "ms", "timezone": "UTC",
        "start_date": start_date, "end_date": end_date,
    })
    return parse_hourly(payload)


def excluded(row: dict, cfg: dict) -> int:
    """1 if this weather observation makes measurements non-assessable."""
    wind = row.get("wind_ms")
    precip = row.get("precip_mm")
    if wind is not None and wind > cfg["max_wind_ms"]:
        return 1
    if precip is not None and precip > cfg["max_precip_mm"]:
        return 1
    return 0


class WeatherPoller(threading.Thread):
    """Daemon thread: poll current weather, write to the database.

    SQLite connections are not shareable across threads, so the poller
    opens its own connection (to the same database file) inside the
    thread; WAL mode makes concurrent writers/readers safe.
    """

    def __init__(self, store, cfg: dict | None = None):
        super().__init__(daemon=True, name="knm-weather")
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.db_path = str(store.path)  # path only; never the connection
        self._stop_evt = threading.Event()
        self._warned = False

    def stop(self):
        self._stop_evt.set()

    def run(self):
        from .storage import Store  # local import to avoid cycle

        store = Store(self.db_path)  # thread-local connection
        try:
            while not self._stop_evt.is_set():
                try:
                    row = fetch_current(self.cfg)
                    row["excluded"] = excluded(row, self.cfg)
                    store.write_weather(row)
                    self._warned = False
                except Exception as e:
                    if not self._warned:
                        log.warning(
                            "weather fetch failed: %s (will keep trying)", e)
                        self._warned = True
                self._stop_evt.wait(self.cfg["poll_s"])
        finally:
            store.close()
