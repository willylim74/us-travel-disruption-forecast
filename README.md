# US Travel Disruption Forecast

A prototype for an Ops team whose employees travel across the US. Enter a route and a date
(e.g. **New York → San Francisco, tomorrow**) and get:

- **Risk**: Low / Moderate / High / Severe, with a 0-100 score
- **Evidence**: every signal behind the score, with its source and a link to verify it
- **Action**: what the traveller or Ops should do
- **Confidence**: how much to trust the answer (trip distance in time, and which sources answered)

It combines four free, public, key-less sources: FAA airport status, NWS weather alerts,
the NWS forecast and Open-Meteo.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py          # opens http://localhost:8501
pytest -q                     # 21 offline tests
```

**Demo mode** (sidebar toggle) replays saved sample data: a winter storm heading for New York
and a ground stop at SFO, with "today" set to Sat Dec 5 2026. Use it when the real weather is calm
or when there's no internet.

**Optional AI summary**: `export ANTHROPIC_API_KEY=...` (and optionally `SUMMARY_MODEL`,
default `claude-opus-5-5`). Without a key the app uses a fixed template summary. Nothing else changes.

Optional settings: `NWS_USER_AGENT` (the NWS asks callers to identify themselves),
`HTTP_TIMEOUT_S` (default 10), `HTTP_CACHE_TTL_S` (default 300).

## How it works

```
app.py (Streamlit: inputs and display only)
   │
   ▼
core/assess.py  assess_trip(origin, destination, when)
   1. airports.py   "New York" -> JFK (+ lat/lon, time zone)
   2. dates.py      "tomorrow" -> 2026-12-06, days_out = 1
   3. sources/      fetched in parallel, each returns normalized Signals
        faa.py        live ground stops, ground delay programs, delays, closures
        nws.py        official alerts + 7-day forecast
        openmeteo.py  16-day forecast (numbers: snow, gusts, WMO weather code)
   4. scoring.py    rules -> score, level, confidence, actions
   5. summarize.py  template, or optional LLM wording of the finished result
```

The code is commented as a walkthrough. Suggested reading order is at the top of
`core/__init__.py`.

### The Signal model

Every source is translated into the same shape: `source, airport, category, title, detail,
severity, points, link, timestamps, action_hint`. After that the scorer doesn't care where a
signal came from. Adding a source means writing one adapter that emits Signals.

### Scoring (deterministic and explainable)

1. Each signal gets points from a rule table in its adapter (e.g. ground stop 70, Blizzard
   Warning 60, ≥6 in of snow 40, gusts ≥40 mph 20).
2. Each airport's score is its **worst** signal. We don't add signals up, because the NWS forecast
   and Open-Meteo often describe the same storm and adding them would count it twice.
3. +5 for each other *category* of evidence (ops / official alert / forecast) that agrees with at
   least 15 points, max +15. Independent agreement makes the risk more believable.
4. Trip score = worse airport + 25% of the other, capped at 100.
5. Levels: Low < 15 ≤ Moderate < 35 ≤ High < 60 ≤ Severe.

Actions come from a per-level playbook plus advice attached to specific signals (e.g. "SFO ground
stop: confirm the flight before leaving for the airport").

### Confidence

| Days out | Base confidence | Why |
|---|---|---|
| 0-2 | High | Short-range forecasts are good. FAA live status applies (today full weight, tomorrow half) |
| 3-6 | Medium | NWS + Open-Meteo forecasts, which can still change |
| 7-15 | Low | Only Open-Meteo reaches this far |
| 16+ | Very low | No forecast. The app shows "Not known yet" and the date to check again |

Any source that fails drops confidence one level and is listed by name. A source being down never
crashes the app: the adapter returns `ok=False` and the report is built from what is available.

## Sources

All four are free, public and need no sign-up or API key. In plain terms:

**1. FAA airport status (NAS Status).** The Federal Aviation Administration (the US government
agency that runs air traffic control) publishes a live feed of what is happening at US airports
right now. The app reads four kinds of event from it: *ground stops* (flights to an airport are
held at their departure airports, the most serious), *ground delay programs* (flights are released
slowly, with an average delay), general *arrival/departure delays*, and *closures* of an airport or
runway for a set time. Limits: it is a snapshot of now, not a forecast, so it counts in full for
travel today, at half weight for tomorrow, and not at all after that (except closures with dates).
It covers US airports only. Check it yourself at [nasstatus.faa.gov](https://nasstatus.faa.gov/).

**2. NWS weather alerts.** The National Weather Service (part of NOAA, the US government's weather
agency) issues official warnings written by its meteorologists for a specific area, such as a
"Winter Storm Warning" or "Dense Fog Advisory". These are the strongest weather evidence in the
app, because a human expert issued them for that place. The app asks for the alerts active at each
airport's location and keeps only those whose start and end times cover the travel day. Limits:
alerts are usually issued at most a few days ahead, so they are not checked for trips 8 or more days
out, and they cover the US only. See [alerts.weather.gov](https://alerts.weather.gov/).

**3. NWS forecast.** The same agency's ordinary day-by-day forecast for a point on the map, in words
("Heavy snow, 90% chance", winds "15 to 30 mph"). The app reads the forecast periods for the travel
day (for example "Saturday" and "Saturday Night") and applies its own rules: snow, ice,
thunderstorms, fog and strong wind are trouble for flights. Limits: it reaches about 7 days ahead
(the app uses it up to 6 days), it is written text so the app has to read keywords, and it covers
the US only. See [weather.gov](https://www.weather.gov/) and the
[API documentation](https://www.weather.gov/documentation/services-web-api).

**4. Open-Meteo.** An open-source weather service that combines forecasts from more than 15
national weather agencies (including NOAA, plus the European ECMWF) into one simple API. The app asks
for numbers for the travel day at each airport: snowfall in inches, rain, chance of rain, strongest
wind gusts in mph, and a standard weather code (for fog, freezing rain, thunderstorms and so on). It
does two jobs: it reaches further ahead than the NWS (about 16 days), so it is the only weather
evidence for trips 7 to 15 days out, and it is a cross-check when the NWS sees the same thing or is
down. Its geocoding service also turns a typed place name like "Boise" into map coordinates, so the
app can pick the nearest airport. Limits: forecasts more than a week out are rough, which is why
confidence drops with distance; and the free API is for non-commercial use, so a production version
(over 10,000 calls a day, or commercial) would need a paid plan. See [open-meteo.com](https://open-meteo.com/).

Quick reference:

| Source | Used for | Horizon | Notes |
|---|---|---|---|
| [FAA NAS Status](https://nasstatus.faa.gov/) `nasstatus.faa.gov/api/airport-status-information` | Ground stops, ground delay programs, arrival/departure delays, closures | Now | XML. Closures carry a time window and are checked against the date. GA/military-only NOTAM restrictions are shown as info with 0 points |
| [NWS alerts](https://www.weather.gov/documentation/services-web-api) `api.weather.gov/alerts/active?point=` | Official warnings/advisories | ~0-7 days | Filtered to alerts whose onset/end covers the travel day in local time |
| [NWS forecast](https://www.weather.gov/documentation/services-web-api) `api.weather.gov/points/{lat},{lon}` → forecast | Day/night forecast text | ~7 days | Keyword and wind rules on the travel day's periods |
| [Open-Meteo](https://open-meteo.com/) forecast + geocoding | Numeric daily forecast, geocoding fallback | 16 days | US units requested (inches, mph) |

Considered but not built in the time box: **BTS on-time statistics** as a historical baseline per
airport, month and hour ("ORD in December is late 28% of the time"). It's the natural next source
for trips beyond the forecast horizon.

## Assumptions

- **Air travel.** Each city resolves to one primary airport. Multi-airport metros pick the main hub
  (NYC → JFK) and the UI shows the alternates. Typing a code (`LGA`) overrides this.
- **Curated airport table** of ~37 major US airports. Other places are geocoded with Open-Meteo and
  mapped to the nearest table airport, and the app states that assumption.
- **"Today" is the origin airport's local date.**
- **Weather at the two endpoints only.** Connections, en-route weather, and airline-specific issues
  (crew, IT outages, strikes) are out of scope.
- **Live FAA status is a snapshot.** It only scores for today and tomorrow.
- **Point thresholds are judgement calls** calibrated by hand, not fitted to outcomes. See
  "Before production".

## Where AI is used

**In the product:** only `core/summarize.py`, and it's optional. The score, level, confidence and
actions are computed by rules before the model is called. The model receives that finished result
as JSON and a system prompt telling it not to change the level and to use only the evidence given.
On any failure (no key, network error, refusal) the app falls back to the template. Reasons:
auditability (the same input always gives the same score), cost and latency (one small call), and
no hallucinated weather in the decision path.

**Building it:** the prototype was built with Claude Code (Anthropic's coding agent) from my
design decisions: architecture, source choice, the rules-not-LLM scoring principle and the
confidence model. Claude wrote most of the code, the tests and this README, and I reviewed them.

## Before production

1. **Service boundary:** put FastAPI in front of the same `core/` (`POST /assess`, returns the
   Assessment as JSON). Streamlit, Slack bots or a batch job become thin clients.
2. **Caching and rate limits:** move the in-process TTL cache to a shared cache (e.g. Redis) with
   per-source TTLs (FAA ~2 min, alerts ~5 min, forecasts ~30-60 min). Add request coalescing,
   backoff, and respect NWS rate guidance with a real contact in the User-Agent.
3. **Proactive alerting:** a scheduled job that pulls upcoming trips from the travel/booking system
   (with flight numbers) and notifies travellers and Ops when the level changes, instead of waiting
   for someone to ask.
4. **Flight-level data:** a flight status/schedule API (paid) for the actual flight and connections,
   plus airline waiver feeds.
5. **Evaluation and calibration:** log every assessment, join to actual outcomes (BTS on-time data,
   cancellations), and tune the point tables and thresholds against precision/recall for "this
   trip was disrupted". Today the numbers are expert guesses.
6. **Historical baseline:** add BTS on-time performance so long-range trips get a seasonal prior
   instead of "no data".
7. **Data quality:** a full airport database (all commercial airports, IATA/ICAO), schema
   validation of each API response, and contract tests that alert when a provider changes its format.
8. **Observability:** structured logs, per-source latency and error metrics, alerts when a source
   is failing, and a status banner in the UI.
9. **Security and access:** SSO in front of the app, secrets in a vault, no PII in LLM prompts, and an
   LLM evaluation set for the summary (faithfulness to the evidence).
10. **Testing:** recorded-response tests for every adapter (more than the hand-made samples here)
    and end-to-end tests against the live APIs in CI on a schedule.
