"""
Tests: small automatic checks that the rules do what we say they do.
Run them with:  pytest -q

They use the saved sample replies in core/sample_data/, so they never touch
the internet and give the same result every time.
"""
from datetime import date

import pytest

from core import assess_trip
from core.airports import resolve
from core.dates import parse_travel_date
from core.demo import DATA, DEMO_TODAY, demo_mode
from core import http
from core.models import Signal, SourceResult
from core.scoring import confidence_for, endpoint_score, level_for, trip_score
from core.sources import faa, nws, openmeteo
from core.airports import AIRPORTS

TODAY = DEMO_TODAY                 # Sat 2026-12-05


@pytest.fixture(autouse=True)
def no_history_model(monkeypatch, tmp_path):
    # These tests check the live sources and the rules, so they pin the numbers
    # they expect. Point the history source at an empty folder so the trained
    # model (when one exists) can't change those numbers. It has its own
    # tests in test_history.py.
    from core.sources import history
    monkeypatch.setattr(history, "MODEL_DIR", tmp_path)
TOMORROW = date(2026, 12, 6)


# ---------------------------------------------------------------- inputs
def test_resolve_city_and_code():
    assert resolve("New York")[0].iata == "JFK"
    assert resolve("sfo")[0].iata == "SFO"
    assert resolve("Chicago, IL")[0].iata == "ORD"
    assert resolve("LGA")[1] is None             # exact code: no assumption note


@pytest.mark.parametrize("text,expected", [
    ("today", TODAY), ("tomorrow", TOMORROW), ("in 3 days", date(2026, 12, 8)),
    ("friday", date(2026, 12, 11)), ("2026-12-24", date(2026, 12, 24)), ("1/3", date(2027, 1, 3)),
])
def test_parse_dates(text, expected):
    assert parse_travel_date(text, TODAY) == expected


def test_bad_date_raises():
    with pytest.raises(ValueError):
        parse_travel_date("someday", TODAY)


# ------------------------------------------------------------------- FAA
def _faa(airports, travel_date):
    return faa.parse((DATA / "faa_status.xml").read_text(), airports, travel_date, TODAY)


def test_faa_today_full_weight():
    out = _faa(["SFO", "EWR", "JFK"], TODAY)
    assert out["SFO"][0].title == "Ground stop in effect" and out["SFO"][0].points == 70
    assert out["EWR"][0].points == 45        # 72-min average ground delay
    assert out["JFK"][0].points == 20        # max 30 min departure delays


def test_faa_tomorrow_half_weight_and_later_ignored():
    assert _faa(["SFO"], TOMORROW)["SFO"][0].points == 35
    assert _faa(["SFO"], date(2026, 12, 9))["SFO"] == []


def test_faa_closures_full_vs_ga_only():
    sna = _faa(["SNA"], TODAY)["SNA"][0]
    assert sna.title == "Airport closed" and sna.points == 80
    assert _faa(["SNA"], TOMORROW)["SNA"] == []          # reopens Dec 5
    las = _faa(["LAS"], TODAY)["LAS"][0]
    assert las.points == 0 and las.severity == "info"    # GA-only restriction


# ------------------------------------------------------------------- NWS
def test_nws_alerts_filtered_to_travel_date():
    import json
    data = json.loads((DATA / "nws_alerts_JFK.json").read_text())
    sigs = nws.parse_alerts(data, AIRPORTS["JFK"], TOMORROW)
    assert [s.title for s in sigs] == ["Winter Storm Warning"]     # wind advisory is Dec 8
    assert sigs[0].points == 45


def test_nws_forecast_rules():
    import json
    data = json.loads((DATA / "nws_forecast_JFK.json").read_text())
    titles = {s.title for s in nws.parse_forecast(data, AIRPORTS["JFK"], TOMORROW)}
    assert "Heavy snow forecast" in titles and "Strong wind forecast (35 mph)" in titles


def test_open_meteo_rules():
    import json
    data = json.loads((DATA / "openmeteo_JFK.json").read_text())
    pts = {s.title.split(":")[0]: s.points for s in openmeteo.parse(data, AIRPORTS["JFK"], TOMORROW)}
    assert pts["Heavy snow"] == 40 and pts["Strong gusts"] == 20


# --------------------------------------------------------------- scoring
def _sig(ap, cat, pts):
    return Signal("x", ap, cat, "t", "d", "moderate", pts, "")


def test_endpoint_takes_worst_plus_corroboration():
    ep = endpoint_score("JFK", [_sig("JFK", "weather_alert", 45), _sig("JFK", "weather_forecast", 40),
                                _sig("JFK", "weather_forecast", 30), _sig("JFK", "airport_ops", 10)])
    # worst = 45; one other *category* >= 15 agrees (forecast) -> +5; ops 10 is too weak
    assert (ep.score, ep.corroborating) == (50, 1)


def test_trip_score_and_levels():
    a, b = endpoint_score("A", [_sig("A", "x", 50)]), endpoint_score("B", [_sig("B", "x", 20)])
    assert trip_score(a, b) == 55
    assert [level_for(s) for s in (0, 15, 35, 60, 100)] == ["Low", "Moderate", "High", "Severe", "Severe"]


def test_confidence_by_horizon_and_failures():
    ok = [SourceResult("s", "A", ok=True)]
    assert confidence_for(1, ok)[0] == "High"
    assert confidence_for(5, ok)[0] == "Medium"
    assert confidence_for(10, ok)[0] == "Low"
    assert confidence_for(30, ok)[0] == "Very low"
    assert confidence_for(1, ok + [SourceResult("FAA", "A", ok=False, error="down")])[0] == "Medium"


# ------------------------------------------------------------ end to end
def test_demo_end_to_end():
    with demo_mode():
        a = assess_trip("New York", "San Francisco", "tomorrow", today=TODAY, use_llm=False)
    assert a.level == "High" and a.score == 59 and a.confidence == "High"
    assert a.signals[0].title == "Winter Storm Warning"
    assert a.summary_by == "template" and "High disruption risk" in a.summary


def test_source_outage_degrades_gracefully():
    def flaky(url, params, parse):
        if "nasstatus" in url:
            raise http.SourceError("HTTP 503 from nasstatus.faa.gov")
        from core.demo import responder
        return responder(url, params, parse)
    http.set_offline_responder(flaky)
    try:
        a = assess_trip("JFK", "SFO", "tomorrow", today=TODAY, use_llm=False)
    finally:
        http.set_offline_responder(None)
    assert a.confidence == "Medium"                       # down one level
    assert any(not r.ok and r.source == "FAA NAS Status" for r in a.sources)
    assert a.level == "High"                              # weather evidence still there


def test_far_future_is_very_low_confidence():
    with demo_mode():
        a = assess_trip("JFK", "SFO", "2027-01-30", today=TODAY, use_llm=False)
    assert a.confidence == "Very low" and a.level == "Low"
    assert all(r.ok for r in a.sources)


def test_past_date_rejected():
    with pytest.raises(ValueError):
        assess_trip("JFK", "SFO", "2026-12-01", today=TODAY, use_llm=False)


def test_city_lookup_failure_is_a_friendly_error(monkeypatch):
    # Pretend the map service is down: resolve() should give a plain
    # ValueError (which the page shows nicely), not a crash.
    import pytest
    from core import airports
    from core.http import SourceError

    def broken(*args, **kwargs):
        raise SourceError("network error")
    monkeypatch.setattr(airports, "get_json", broken)
    with pytest.raises(ValueError, match="Couldn't look up 'Boise'"):
        airports.resolve("Boise")


# ---------------------------------------------------------- blind spots
def _all_down(url, params, parse):
    raise http.SourceError("network error: ProxyError")


def test_everything_down_is_unknown_not_low():
    # The worst possible mistake: the internet is down, nothing is found,
    # and the tool says "Low, travel as planned". It must say "Unknown".
    http.set_offline_responder(_all_down)
    try:
        a = assess_trip("JFK", "SFO", "tomorrow", today=TODAY, use_llm=False)
    finally:
        http.set_offline_responder(None)
    assert a.level == "Unknown" and a.confidence == "Very low"
    assert a.unchecked_airports == ["JFK", "SFO"]
    assert "No action needed" not in " ".join(a.actions)
    assert "could not be checked" in a.actions[0]
    assert "risk unknown" in a.summary


def test_one_end_blind_keeps_found_evidence():
    # Weather at SFO can't be checked, but the JFK storm was found: keep the
    # real level (High), add the warning, and drop confidence to the bottom.
    def sfo_weather_down(url, params, parse):
        from core.demo import responder
        sfo = AIRPORTS["SFO"]
        if str(sfo.lat)[:6] in str(params.get("point", "")) + str(params.get("latitude", "")) + url:
            raise http.SourceError("HTTP 503")
        return responder(url, params, parse)
    http.set_offline_responder(sfo_weather_down)
    try:
        a = assess_trip("JFK", "SFO", "tomorrow", today=TODAY, use_llm=False)
    finally:
        http.set_offline_responder(None)
    assert a.unchecked_airports == ["SFO"]
    assert a.level == "High" and a.confidence == "Very low"
    assert "SFO could not be checked" in a.actions[0]


def test_far_future_is_not_a_blind_spot():
    # Beyond the forecasts, sources are skipped on purpose, not failed.
    http.set_offline_responder(_all_down)
    try:
        a = assess_trip("JFK", "SFO", "2027-01-30", today=TODAY, use_llm=False)
    finally:
        http.set_offline_responder(None)
    assert a.unchecked_airports == []
