"""
airports.py - turn what the user typed ("New York", "sfo", "Boise") into
one real airport with map coordinates.

ASSUMPTION: employees fly. Air travel is where most business-trip
disruption happens, and airports give us a precise place to check the
weather and the FAA's live status. (Road or rail would need other sources.)

HOW IT WORKS, in order of preference:
1. If they typed an airport code we know ("SFO"), use it.
2. If they typed a city we know ("San Francisco", "NYC"), use that city's
   main airport, and tell them which one we picked.
3. Otherwise ask a free map service (Open-Meteo geocoding) where that place
   is, then pick the closest airport in our list, and tell them clearly
   that we made that assumption.

The list below is hand-written on purpose: it covers the big US hubs, works
without internet, and never confuses Portland, Oregon with Portland, Maine.
In production this list would come from a full airport database.
"""
from __future__ import annotations

import math
import re
from typing import Optional

from .http import SourceError, get_json
from .models import Airport

# Short names for the four main US time zones, to keep the table readable.
E, C, M, P = "America/New_York", "America/Chicago", "America/Denver", "America/Los_Angeles"

# Each row: code, name, city, state, latitude, longitude, time zone.
_AIRPORTS = [
    Airport("ATL", "Hartsfield-Jackson Atlanta Intl", "Atlanta", "GA", 33.6407, -84.4277, E),
    Airport("AUS", "Austin-Bergstrom Intl", "Austin", "TX", 30.1975, -97.6664, C),
    Airport("BNA", "Nashville Intl", "Nashville", "TN", 36.1263, -86.6774, C),
    Airport("BOS", "Boston Logan Intl", "Boston", "MA", 42.3656, -71.0096, E),
    Airport("BWI", "Baltimore/Washington Intl", "Baltimore", "MD", 39.1754, -76.6683, E),
    Airport("CLT", "Charlotte Douglas Intl", "Charlotte", "NC", 35.2144, -80.9473, E),
    Airport("DCA", "Reagan Washington National", "Washington", "DC", 38.8512, -77.0402, E),
    Airport("DEN", "Denver Intl", "Denver", "CO", 39.8561, -104.6737, M),
    Airport("DFW", "Dallas/Fort Worth Intl", "Dallas", "TX", 32.8998, -97.0403, C),
    Airport("DTW", "Detroit Metro Wayne County", "Detroit", "MI", 42.2162, -83.3554, E),
    Airport("EWR", "Newark Liberty Intl", "Newark", "NJ", 40.6895, -74.1745, E),
    Airport("FLL", "Fort Lauderdale-Hollywood Intl", "Fort Lauderdale", "FL", 26.0742, -80.1506, E),
    Airport("HNL", "Daniel K. Inouye Intl", "Honolulu", "HI", 21.3187, -157.9225, "Pacific/Honolulu"),
    Airport("IAD", "Washington Dulles Intl", "Dulles", "VA", 38.9531, -77.4565, E),
    Airport("IAH", "George Bush Intercontinental", "Houston", "TX", 29.9902, -95.3368, C),
    Airport("JFK", "John F. Kennedy Intl", "New York", "NY", 40.6413, -73.7781, E),
    Airport("LAS", "Harry Reid Intl", "Las Vegas", "NV", 36.0840, -115.1537, P),
    Airport("LAX", "Los Angeles Intl", "Los Angeles", "CA", 33.9416, -118.4085, P),
    Airport("LGA", "LaGuardia", "New York", "NY", 40.7769, -73.8740, E),
    Airport("MCO", "Orlando Intl", "Orlando", "FL", 28.4312, -81.3081, E),
    Airport("MDW", "Chicago Midway", "Chicago", "IL", 41.7868, -87.7522, C),
    Airport("MIA", "Miami Intl", "Miami", "FL", 25.7959, -80.2870, E),
    Airport("MSP", "Minneapolis-St Paul Intl", "Minneapolis", "MN", 44.8848, -93.2223, C),
    Airport("MSY", "Louis Armstrong New Orleans Intl", "New Orleans", "LA", 29.9934, -90.2580, C),
    Airport("ORD", "Chicago O'Hare Intl", "Chicago", "IL", 41.9742, -87.9073, C),
    Airport("PDX", "Portland Intl", "Portland", "OR", 45.5898, -122.5951, P),
    Airport("PHL", "Philadelphia Intl", "Philadelphia", "PA", 39.8744, -75.2424, E),
    Airport("PHX", "Phoenix Sky Harbor Intl", "Phoenix", "AZ", 33.4352, -112.0101, "America/Phoenix"),
    Airport("SAN", "San Diego Intl", "San Diego", "CA", 32.7338, -117.1933, P),
    Airport("SEA", "Seattle-Tacoma Intl", "Seattle", "WA", 47.4502, -122.3088, P),
    Airport("SFO", "San Francisco Intl", "San Francisco", "CA", 37.6213, -122.3790, P),
    Airport("SNA", "John Wayne (Orange County)", "Santa Ana", "CA", 33.6762, -117.8675, P),
    Airport("SJC", "San Jose Mineta Intl", "San Jose", "CA", 37.3639, -121.9289, P),
    Airport("SLC", "Salt Lake City Intl", "Salt Lake City", "UT", 40.7899, -111.9791, M),
    Airport("STL", "St. Louis Lambert Intl", "St. Louis", "MO", 38.7487, -90.3700, C),
    Airport("TPA", "Tampa Intl", "Tampa", "FL", 27.9755, -82.5332, E),
    Airport("ANC", "Ted Stevens Anchorage Intl", "Anchorage", "AK", 61.1743, -149.9983, "America/Anchorage"),
]
# The same list as a lookup table, so AIRPORTS["SFO"] finds SFO instantly.
AIRPORTS = {a.iata: a for a in _AIRPORTS}

# Nicknames and city names -> the main airport for that city. Cities with
# several airports (New York has JFK, LaGuardia and Newark) map to the
# busiest one; the user can type a code like "LGA" to choose another.
_ALIASES = {
    "new york": "JFK", "nyc": "JFK", "new york city": "JFK", "manhattan": "JFK",
    "newark": "EWR", "chicago": "ORD", "washington": "DCA", "washington dc": "DCA",
    "dc": "DCA", "dulles": "IAD", "san francisco": "SFO", "sf": "SFO", "bay area": "SFO",
    "la": "LAX", "los angeles": "LAX", "dallas": "DFW", "fort worth": "DFW",
    "houston": "IAH", "minneapolis": "MSP", "st paul": "MSP", "saint paul": "MSP",
    "st louis": "STL", "saint louis": "STL", "vegas": "LAS", "las vegas": "LAS",
    "salt lake city": "SLC", "slc": "SLC", "portland": "PDX", "new orleans": "MSY",
    "fort lauderdale": "FLL", "orange county": "SNA",
}
# The other airports in the same metro area, shown to the user as a hint.
METRO_ALTERNATES = {"JFK": ["LGA", "EWR"], "LGA": ["JFK", "EWR"], "EWR": ["JFK", "LGA"],
                    "ORD": ["MDW"], "MDW": ["ORD"], "DCA": ["IAD", "BWI"], "IAD": ["DCA", "BWI"],
                    "SFO": ["SJC"], "SJC": ["SFO"]}


def _norm(text: str) -> str:
    """Tidy up typing: 'San Francisco, CA ' -> 'san francisco'."""
    text = text.lower().strip()
    text = re.sub(r"[.,]", " ", text)
    text = re.sub(r"\b(ny|ca|il|tx|fl|wa|ma|co|ga|usa|us)\b$", "", text.strip())
    return re.sub(r"\s+", " ", text).strip()


def _haversine_km(a_lat, a_lon, b_lat, b_lon) -> float:
    """Straight-line distance in km between two points on the globe.
    (The 'haversine' formula: the standard way to measure distance on a sphere.)"""
    r = 6371.0
    p1, p2 = math.radians(a_lat), math.radians(b_lat)
    dp, dl = p2 - p1, math.radians(b_lon - a_lon)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def nearest_airport(lat: float, lon: float) -> tuple[Airport, float]:
    """Of all the airports in our list, which is closest to this point?"""
    best = min(_AIRPORTS, key=lambda a: _haversine_km(lat, lon, a.lat, a.lon))
    return best, _haversine_km(lat, lon, best.lat, best.lon)


def resolve(query: str) -> tuple[Airport, Optional[str]]:
    """
    Return (airport, note). The note explains any assumption we made, so the
    screen can show it. It is None when the user typed an exact airport code.
    """
    raw = query.strip()
    if not raw:
        raise ValueError("Empty location")
    # 1. An exact airport code?
    code = raw.upper()
    if code in AIRPORTS:
        return AIRPORTS[code], None
    # 2. A city name or nickname we know?
    key = _norm(raw)
    if key in _ALIASES and _ALIASES[key] in AIRPORTS:
        ap = AIRPORTS[_ALIASES[key]]
        alts = METRO_ALTERNATES.get(ap.iata)
        note = f"'{raw}' mapped to {ap.iata}" + (f" (other airports: {', '.join(alts)})" if alts else "")
        return ap, note
    for ap in _AIRPORTS:
        if key == ap.city.lower():
            return ap, f"'{raw}' mapped to {ap.iata}"
    # 3. Anything else: ask the map service where it is (US places only),
    #    then take the nearest airport from our list.
    #    If the map service can't be reached (no internet, site down), we
    #    turn that technical failure into a plain message for the user,
    #    instead of letting the page crash with an error dump.
    try:
        data = get_json(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": raw.split(",")[0].strip(), "count": 5, "countryCode": "US", "language": "en"},
        )
    except SourceError:
        raise ValueError(f"Couldn't look up '{raw}' right now (the map service didn't respond). "
                         "Pick an airport from the list, or try again in a moment.") from None
    results = (data or {}).get("results") or []
    if not results:
        raise ValueError(f"Could not find a US location for '{raw}'")
    hit = results[0]
    ap, km = nearest_airport(hit["latitude"], hit["longitude"])
    place = ", ".join(x for x in [hit.get("name"), hit.get("admin1")] if x)
    return ap, (f"'{raw}' geocoded to {place}; nearest major airport in the table is "
                f"{ap.iata} ({km:.0f} km away). Assumption: the traveller flies from there.")
