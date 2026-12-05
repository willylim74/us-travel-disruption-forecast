"""
nws.py - the US National Weather Service (api.weather.gov). Free, no key.

We use it for two different things, and treat them as two separate sources:

1. ALERTS: official warnings issued by meteorologists, e.g. "Winter Storm
   Warning" or "Dense Fog Advisory". These are the strongest weather
   evidence because a human expert issued them for that exact area.

2. FORECAST: the normal day-by-day forecast (about 7 days ahead), e.g.
   "Heavy snow, 90% chance". We read the words and numbers and apply our
   own rules (snow, ice, thunderstorms, fog, strong wind = trouble for flights).

How the NWS API works: you first ask "/points/{lat},{lon}" which tells you
the web address of the forecast for that spot, then you ask that address.
Alerts are asked for directly by point.
"""
from __future__ import annotations

import re
from datetime import date, datetime
from zoneinfo import ZoneInfo

from ..http import SourceError, get_json
from ..models import Airport, Signal, SourceResult

ALERTS = "NWS Alerts"
FORECAST = "NWS Forecast"
BASE = "https://api.weather.gov"
FORECAST_HORIZON_DAYS = 6   # NWS forecasts reach about 7 days; day 7 is only partly covered

# --- Rules for ALERTS ---
# Points per alert type, chosen for how much each one disrupts AIR travel.
# A tornado warning lasts minutes; a blizzard can shut an airport for a day.
ALERT_POINTS = {
    "Blizzard Warning": 60, "Ice Storm Warning": 60, "Hurricane Warning": 70,
    "Tropical Storm Warning": 45, "Winter Storm Warning": 45, "Hurricane Watch": 35,
    "Tornado Warning": 40, "Severe Thunderstorm Warning": 30, "High Wind Warning": 35,
    "Extreme Wind Warning": 60, "Winter Storm Watch": 25, "Tropical Storm Watch": 25,
    "Winter Weather Advisory": 20, "Freezing Rain Advisory": 30, "Dense Fog Advisory": 20,
    "Freezing Fog Advisory": 25, "Lake Effect Snow Warning": 40, "Wind Advisory": 12,
    "Severe Thunderstorm Watch": 15, "Tornado Watch": 15, "Excessive Heat Warning": 8,
    "Extreme Heat Warning": 8, "Dust Storm Warning": 30, "Flood Warning": 8, "Flash Flood Warning": 12,
}
# If an alert type is not in the list above, fall back on the NWS's own severity word.
SEVERITY_FALLBACK = {"Extreme": 40, "Severe": 25, "Moderate": 10, "Minor": 3}

# --- Rules for the FORECAST text: (word to look for, points, label, needs high rain chance?) ---
FORECAST_RULES = [
    (r"blizzard", 55, "Blizzard conditions forecast", False),
    (r"freezing rain|ice storm|sleet|freezing drizzle", 40, "Freezing rain / ice forecast", False),
    (r"heavy snow", 35, "Heavy snow forecast", False),
    (r"snow", 20, "Snow forecast", True),
    (r"thunderstorm|t-storm", 20, "Thunderstorms forecast", True),
    (r"fog", 10, "Fog forecast", False),
]


def _severity_word(points: int) -> str:
    """Turn points into a word, used consistently by every source."""
    return ("severe" if points >= 55 else "major" if points >= 35 else
            "moderate" if points >= 15 else "minor" if points > 0 else "info")


def _dt(s):
    """Read an ISO date-time string like '2026-12-06T06:00:00-05:00' (or None)."""
    try:
        return datetime.fromisoformat(s) if s else None
    except ValueError:
        return None


# ----------------------------------------------------------------- ALERTS
def parse_alerts(data: dict, ap: Airport, travel_date: date) -> list[Signal]:
    signals = []
    tz = ZoneInfo(ap.tz)
    for feat in (data or {}).get("features", []):
        p = feat.get("properties", {})
        event = p.get("event", "Weather alert")
        start = _dt(p.get("onset")) or _dt(p.get("effective"))
        end = _dt(p.get("ends")) or _dt(p.get("expires"))
        # Only count alerts whose time window touches the travel day
        # (converted to the airport's local time).
        if start and start.astimezone(tz).date() > travel_date:
            continue
        if end and end.astimezone(tz).date() < travel_date:
            continue
        pts = ALERT_POINTS.get(event, SEVERITY_FALLBACK.get(p.get("severity"), 5))
        when = ""
        if start or end:
            when = (f" In effect {start.astimezone(tz):%a %b %d %I:%M %p}" if start else "") + \
                   (f" until {end.astimezone(tz):%a %b %d %I:%M %p} local." if end else ".")
        signals.append(Signal(
            ALERTS, ap.iata, "weather_alert", event,
            (p.get("headline") or event) + "." + when,
            _severity_word(pts), pts,
            link=f"https://alerts.weather.gov/search?point={ap.lat},{ap.lon}",
            observed_at=_dt(p.get("sent")), valid_from=start, valid_to=end,
            action_hint=(f"Official {event} near {ap.iata}: check your airline for a travel waiver "
                         "(free date change) and consider moving the trip." if pts >= 35 else None),
        ))
    return signals


def fetch_alerts(ap: Airport, travel_date: date, days_out: int) -> SourceResult:
    link = f"https://alerts.weather.gov/search?point={ap.lat},{ap.lon}"
    # Alerts are issued at most a few days ahead. For a trip further out,
    # an alert active today can't tell us about the travel day.
    if days_out > 7:
        return SourceResult(ALERTS, ap.iata, ok=True, link=link,
                            skipped_reason="Alerts are only issued a few days ahead; not checked for a date 8+ days out.")
    try:
        data = get_json(f"{BASE}/alerts/active", params={"point": f"{ap.lat},{ap.lon}"})
        return SourceResult(ALERTS, ap.iata, ok=True, signals=parse_alerts(data, ap, travel_date), link=link)
    except SourceError as exc:
        return SourceResult(ALERTS, ap.iata, ok=False, error=str(exc), link=link)


# --------------------------------------------------------------- FORECAST
def _max_mph(wind_text: str) -> int:
    """'10 to 25 mph' -> 25. Takes the biggest number in the text."""
    nums = [int(n) for n in re.findall(r"\d+", wind_text or "")]
    return max(nums) if nums else 0


def parse_forecast(data: dict, ap: Airport, travel_date: date) -> list[Signal]:
    """Look at the forecast periods ('Tonight', 'Saturday', ...) on the travel
    date and turn anything risky into Signals (worst match per period)."""
    periods = (data or {}).get("properties", {}).get("periods", [])
    signals: list[Signal] = []
    for per in periods:
        start = _dt(per.get("startTime"))
        if not start or start.date() != travel_date:   # times are already in local airport time
            continue
        text = f"{per.get('shortForecast', '')} {per.get('detailedForecast', '')}".lower()
        pop = (per.get("probabilityOfPrecipitation") or {}).get("value") or 0  # chance of rain/snow, %
        wind = _max_mph(per.get("windSpeed", ""))
        found = []
        for pattern, pts, label, needs_pop in FORECAST_RULES:
            if re.search(pattern, text):
                # "Slight chance of snow" with 20% shouldn't score like a certainty.
                if needs_pop and pop and pop < 40:
                    pts = pts // 2
                found.append((pts, label))
                break  # rules are ordered worst-first; take the first match
        if wind >= 35:
            found.append((25, f"Strong wind forecast ({wind} mph)"))
        elif wind >= 25:
            found.append((12, f"Gusty wind forecast ({wind} mph)"))
        for pts, label in found:
            signals.append(Signal(
                FORECAST, ap.iata, "weather_forecast", label,
                f"{per.get('name')}: {per.get('shortForecast')}. Precip chance {pop}%, wind {per.get('windSpeed')}.",
                _severity_word(pts), pts,
                link=f"https://forecast.weather.gov/MapClick.php?lat={ap.lat}&lon={ap.lon}",
                valid_from=start, valid_to=_dt(per.get("endTime")),
            ))
    return signals


def fetch_forecast(ap: Airport, travel_date: date, days_out: int) -> SourceResult:
    link = f"https://forecast.weather.gov/MapClick.php?lat={ap.lat}&lon={ap.lon}"
    if days_out > FORECAST_HORIZON_DAYS:
        return SourceResult(FORECAST, ap.iata, ok=True, link=link,
                            skipped_reason=f"Date is beyond the NWS ~7-day forecast range.")
    try:
        # Step 1: ask which forecast office/grid covers this point.
        points = get_json(f"{BASE}/points/{ap.lat:.4f},{ap.lon:.4f}")
        url = points["properties"]["forecast"]
        # Step 2: fetch that forecast.
        data = get_json(url)
        return SourceResult(FORECAST, ap.iata, ok=True, signals=parse_forecast(data, ap, travel_date), link=link)
    except (SourceError, KeyError, TypeError) as exc:
        return SourceResult(FORECAST, ap.iata, ok=False, error=str(exc) or "unexpected response", link=link)
