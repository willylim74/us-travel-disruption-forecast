"""
demo.py - a pretend world for demos and tests, built from saved replies.

The scenario: on Sat Dec 5 2026, a winter storm is heading for New York and
a ground stop is in effect at San Francisco. Asking "New York -> San
Francisco, tomorrow" in demo mode shows a full, realistic assessment
without needing the internet or real bad weather.

It works by plugging a "responder" into http.py: instead of calling the
real websites, http.py asks this file, which hands back a saved file from
core/sample_data/ that has the same shape as the real reply.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from . import http

DATA = Path(__file__).parent / "sample_data"
DEMO_TODAY = date(2026, 12, 5)          # the pretend "today" for the scenario
STORM_AIRPORTS = {"JFK", "LGA", "EWR"}  # where the sample snowstorm is
_STORM_POINTS = {"40.6413,-73.7781", "40.7769,-73.8740", "40.6895,-74.1745"}


def _load(name: str, parse: str):
    text = (DATA / name).read_text()
    return json.loads(text) if parse == "json" else text


def responder(url: str, params: dict, parse: str):
    if "nasstatus.faa.gov" in url:
        return _load("faa_status.xml", parse)
    if "/alerts/active" in url:
        stormy = params.get("point") in _STORM_POINTS
        return _load("nws_alerts_JFK.json" if stormy else "nws_alerts_empty.json", parse)
    if "/points/" in url:
        latlon = url.rsplit("/", 1)[-1]
        key = "JFK" if any(latlon.startswith(p.split(",")[0][:6]) for p in _STORM_POINTS) else "calm"
        # The real API answers with the address of the forecast; we invent one.
        return {"properties": {"forecast": f"https://api.weather.gov/demo-forecast/{key}"}}
    if "/demo-forecast/" in url:
        return _load("nws_forecast_JFK.json" if url.endswith("JFK") else "nws_forecast_calm.json", parse)
    if "api.open-meteo.com" in url:
        stormy = f"{params.get('latitude')},{params.get('longitude')}" in _STORM_POINTS
        return _load("openmeteo_JFK.json" if stormy else "openmeteo_calm.json", parse)
    if "geocoding-api.open-meteo.com" in url:
        return {"results": []}
    raise http.SourceError(f"no demo data for {url}")


@contextmanager
def demo_mode():
    """Use as:  with demo_mode(): assess_trip(...)  - real internet is not touched."""
    http.set_offline_responder(responder)
    try:
        yield
    finally:
        http.set_offline_responder(None)
