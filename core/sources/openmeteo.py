"""
openmeteo.py - Open-Meteo, a free global weather forecast service (no key).

WHY A SECOND WEATHER SOURCE?
1. It reaches further ahead: about 16 days, versus about 7 for the NWS.
   So for a trip 10 days away it is the only weather evidence we have
   (and the app says confidence is Low, because long forecasts are shaky).
2. It is a cross-check. When the NWS and Open-Meteo both see snow, we can
   be more sure. When the NWS is down, we still have a forecast.

Unlike the NWS (which gives words like "Heavy Snow"), Open-Meteo gives
numbers: inches of snow, wind gusts in mph, and a "weather code" (a number
the World Meteorological Organization uses for conditions like fog or
thunderstorms). Our rules below turn those numbers into points.
"""
from __future__ import annotations

from datetime import date

from ..http import SourceError, get_json
from ..models import Airport, Signal, SourceResult

NAME = "Open-Meteo"
URL = "https://api.open-meteo.com/v1/forecast"
FORECAST_HORIZON_DAYS = 15

# WMO weather codes we care about -> (points, description).
WEATHER_CODES = {
    45: (10, "Fog"), 48: (15, "Freezing fog"),
    56: (25, "Freezing drizzle"), 57: (30, "Heavy freezing drizzle"),
    66: (35, "Freezing rain"), 67: (45, "Heavy freezing rain"),
    75: (30, "Heavy snowfall"), 86: (30, "Heavy snow showers"),
    95: (20, "Thunderstorms"), 96: (30, "Thunderstorms with hail"), 99: (35, "Severe thunderstorms with hail"),
}


def _severity_word(points: int) -> str:
    return ("severe" if points >= 55 else "major" if points >= 35 else
            "moderate" if points >= 15 else "minor" if points > 0 else "info")


def parse(data: dict, ap: Airport, travel_date: date) -> list[Signal]:
    daily = (data or {}).get("daily", {})
    dates = daily.get("time", [])
    if travel_date.isoformat() not in dates:
        return []
    i = dates.index(travel_date.isoformat())   # the column for our travel date

    def val(name):
        """Read one daily value for the travel date (0 if missing)."""
        v = (daily.get(name) or [None] * (i + 1))[i]
        return v or 0

    snow_in = val("snowfall_sum")                 # inches (we asked for US units)
    precip_in = val("precipitation_sum")
    gust_mph = val("wind_gusts_10m_max")
    pop = val("precipitation_probability_max")    # % chance
    code = int(val("weather_code"))

    found = []
    # Snow: airports have to de-ice planes and clear runways, which slows everything.
    if snow_in >= 6:
        found.append((40, f"Heavy snow: {snow_in:.1f} in expected"))
    elif snow_in >= 2:
        found.append((25, f"Snow: {snow_in:.1f} in expected"))
    elif snow_in >= 0.5:
        found.append((10, f"Light snow: {snow_in:.1f} in expected"))
    # Wind gusts: strong crosswinds reduce how many planes can land per hour.
    if gust_mph >= 50:
        found.append((35, f"Very strong gusts: {gust_mph:.0f} mph"))
    elif gust_mph >= 40:
        found.append((20, f"Strong gusts: {gust_mph:.0f} mph"))
    elif gust_mph >= 30:
        found.append((8, f"Gusty: {gust_mph:.0f} mph"))
    # Conditions like fog, ice or thunderstorms, from the weather code.
    if code in WEATHER_CODES:
        pts, label = WEATHER_CODES[code]
        if code >= 95 and pop and pop < 40:   # a low-chance thunderstorm counts for less
            pts //= 2
        found.append((pts, label))
    # Heavy rain on its own is a smaller problem, but adds up.
    if precip_in >= 1.0 and snow_in < 0.5:
        found.append((12, f"Heavy rain: {precip_in:.1f} in expected"))

    detail = (f"Daily forecast for {travel_date:%a %b %d}: snow {snow_in:.1f} in, precip {precip_in:.2f} in "
              f"({pop:.0f}% chance), max gusts {gust_mph:.0f} mph, WMO code {code}.")
    link = f"https://open-meteo.com/en/docs#latitude={ap.lat}&longitude={ap.lon}"
    return [Signal(NAME, ap.iata, "weather_forecast", label, detail, _severity_word(pts), pts, link)
            for pts, label in found]


def fetch(ap: Airport, travel_date: date, days_out: int) -> SourceResult:
    link = "https://open-meteo.com/"
    if days_out > FORECAST_HORIZON_DAYS:
        return SourceResult(NAME, ap.iata, ok=True, link=link,
                            skipped_reason="Date is beyond Open-Meteo's 16-day forecast range.")
    params = {
        "latitude": ap.lat, "longitude": ap.lon, "timezone": ap.tz,
        "daily": "weather_code,snowfall_sum,precipitation_sum,precipitation_probability_max,wind_gusts_10m_max",
        "wind_speed_unit": "mph", "precipitation_unit": "inch",
        "start_date": travel_date.isoformat(), "end_date": travel_date.isoformat(),
    }
    try:
        data = get_json(URL, params=params)
        return SourceResult(NAME, ap.iata, ok=True, signals=parse(data, ap, travel_date), link=link)
    except SourceError as exc:
        return SourceResult(NAME, ap.iata, ok=False, error=str(exc), link=link)
