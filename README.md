# US Travel Disruption Forecast

**What this is:** a small working prototype of a tool for an operations ("Ops") team whose staff fly
around the US for work. You pick where someone is flying from, where they are flying to, and the
date. The tool checks public airport and weather information and tells you whether the trip is
likely to be disrupted, and what to do about it.

For example, pick **New York → San Francisco, tomorrow**, and you get four things back:

- **Risk:** how likely the trip is to be disrupted, as a word (Low, Moderate, High or Severe) and a
  score from 0 to 100.
- **Evidence:** every piece of information behind that score, where it came from, and a link so you
  can check it yourself.
- **Action:** what the traveller or the Ops team should do, such as "rebook to an earlier flight".
- **Confidence:** how much to trust the answer. A trip tomorrow can be judged far better than one
  three weeks away, and the answer is weaker if one of the sources didn't respond.

The information comes from four free public services that need no account or password ("API key"):
the FAA's live airport status, National Weather Service (NWS) alerts, the NWS forecast, and
Open-Meteo. Each is described under [Sources](#sources).

## How to run it

You need Python installed. In a terminal, from this folder:

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py          # opens the app in your browser at http://localhost:8501
pytest -q                     # runs the 24 automatic checks (no internet needed)
```

Line by line: the first line makes a private, self-contained Python setup for this project (a
"virtual environment") so nothing clashes with other software on your computer. The second
installs the libraries the app needs. The third starts the app. The fourth runs the automatic tests,
small programs that check the code still gives the right answers.

On the page, **From** and **To** are drop-down lists of 37 major US airports (type a few letters
to jump to one; a city that isn't listed, like "Boise", can be typed in and the app finds the
nearest airport). **Travel date** is a calendar from today up to 30 days ahead.

**Demo mode** (a switch in the left-hand sidebar) uses saved example data instead of the live
internet: a winter storm heading for New York and a "ground stop" at San Francisco, with "today"
set to Saturday Dec 5 2026. Use it when the real weather is calm, or when there's no internet.

**Optional AI-written summary:** if you set an Anthropic API key
(`export ANTHROPIC_API_KEY=...`), an AI model writes the short summary paragraph. You can choose
the model with `SUMMARY_MODEL` (default `claude-opus-5-5`). Without a key the app uses a fixed
fill-in-the-blanks summary. Nothing else changes: the AI never sets the score.

Other optional settings: `NWS_USER_AGENT` (the National Weather Service asks every program that
uses it to send a name tag identifying itself), `HTTP_TIMEOUT_S` (how many seconds to wait for a
website before giving up, default 10) and `HTTP_CACHE_TTL_S` (how many seconds to reuse an answer
already fetched before asking again, default 300).

## How it works

The work happens in five steps. The web page itself (`app.py`, built with Streamlit, a Python
library that turns a script into a web page) only collects the inputs and shows the results. All
the thinking is in the `core/` folder, so the same logic could later sit behind a different screen
or a chat bot.

```mermaid
flowchart TD
    U["You pick: From, To, Travel date"] --> A["Find the airports<br/>(e.g. New York → JFK)<br/>and how many days away the trip is"]

    A --> S1["FAA airport status<br/>live ground stops, delays, closures"]
    A --> S2["NWS weather alerts<br/>official warnings"]
    A --> S3["NWS forecast<br/>about 7 days ahead"]
    A --> S4["Open-Meteo forecast<br/>about 16 days ahead"]

    S1 --> SIG["Signals<br/>every piece of evidence in one common format"]
    S2 --> SIG
    S3 --> SIG
    S4 --> SIG

    SIG --> R["Scoring rules<br/>points per piece of evidence,<br/>worst one per airport counts"]
    R --> OUT["Result"]

    OUT --> O1["Risk<br/>Low / Moderate / High / Severe + score"]
    OUT --> O2["Evidence<br/>with links to check it"]
    OUT --> O3["What to do"]
    OUT --> O4["Confidence"]

    OUT -. "optional" .-> AI["AI-written summary<br/>wording only, never changes the score"]
    OUT --> T["Template summary<br/>when no AI is used"]
```

The four sources are asked at the same time. If one doesn't answer, the app carries on with the
rest and lowers its confidence.

In more detail, with the file that does each step:

```
app.py (the web page: inputs and display only)
   │
   ▼
core/assess.py  assess_trip(origin, destination, when)
   1. airports.py   "New York" -> JFK airport (+ its map position and time zone)
   2. dates.py      "tomorrow" -> 2026-12-06, which is 1 day away
   3. sources/      ask all the sources at the same time; each answer is turned into "Signals"
        faa.py        live ground stops, slowed departures, delays, closures
        nws.py        official weather warnings + 7-day forecast
        openmeteo.py  16-day forecast as numbers (snow, wind gusts, weather type)
   4. scoring.py    fixed rules -> score, risk level, confidence, actions
   5. summarize.py  writes the summary: a template, or optionally an AI model
```

The code is commented like a tutorial, written to be read by a non-programmer. A suggested
reading order is at the top of `core/__init__.py`.

### One common format for all evidence ("Signals")

Each source answers in its own format: the FAA in XML (a tag-based format like `<ARPT>SFO</ARPT>`),
the weather services in JSON (a common text format for data). The app translates every piece of
evidence into one standard record, called a **Signal**, with the same fields: source, airport,
category, title, detail, severity, points, link, times, and a suggested action. After that, the
scoring step doesn't need to know where a signal came from. Adding a new source only means writing
one translator ("adapter") that produces Signals.

### How the score is worked out

The score comes from fixed, written-down rules, not from AI, so the same situation always gives the
same score and anyone can check why.

1. Each piece of evidence gets points from a table in its source's file. For example: a ground stop
   is 70 points, a Blizzard Warning 60, 6 inches or more of snow 40, wind gusts of 40 mph or more 20.
2. Each airport's score is its **single worst** piece of evidence. Points are not added up, because
   two weather forecasts often describe the same storm, and adding them would count it twice.
3. If other *kinds* of evidence agree (airport operations, an official warning, a forecast), each
   one that is worth at least 15 points adds 5, up to 15 extra. Two independent sources seeing the
   same problem makes it more believable.
4. The trip's score is the worse airport's score plus a quarter of the other airport's, with a
   maximum of 100.
5. The score becomes a level: under 15 is Low, 15 to 34 Moderate, 35 to 59 High, 60 or more Severe.

The suggested actions come from a standard list for each level, plus specific advice attached to
individual pieces of evidence (for example "SFO ground stop: confirm the flight before leaving for
the airport").

### How confidence is worked out

| How far away the trip is | Confidence | Why |
|---|---|---|
| 0 to 2 days | High | Short-range forecasts are good, and the FAA's live status applies (in full today, at half weight tomorrow) |
| 3 to 6 days | Medium | Both weather forecasts cover it, but they can still change |
| 7 to 15 days | Low | Only Open-Meteo forecasts this far ahead |
| 16+ days | Very low | No forecast reaches this far. The app shows "Not known yet" (never "Low") and the date to check again |

If any source fails to answer, confidence drops one step and the page names the missing source. A
source being down never crashes the app: the app simply works with what it has.

## Sources

All four are free, public and need no sign-up or API key.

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
(the app uses it up to 6 days), it is written text so the app has to look for keywords, and it
covers the US only. See [weather.gov](https://www.weather.gov/) and the
[API documentation](https://www.weather.gov/documentation/services-web-api).

**4. Open-Meteo.** An open-source weather service that combines forecasts from more than 15
national weather agencies (including NOAA, plus the European ECMWF) into one simple service. The
app asks for numbers for the travel day at each airport: snowfall in inches, rain, chance of rain,
strongest wind gusts in mph, and a standard weather code (for fog, freezing rain, thunderstorms and
so on). It does two jobs: it reaches further ahead than the NWS (about 16 days), so it is the only
weather evidence for trips 7 to 15 days out, and it is a cross-check when the NWS sees the same
thing or is down. Its "geocoding" service also turns a typed place name like "Boise" into map
coordinates, so the app can pick the nearest airport. Limits: forecasts more than a week out are
rough, which is why confidence drops with distance; and the free service is for non-commercial use,
so a production version (over 10,000 requests a day, or commercial) would need a paid plan. See
[open-meteo.com](https://open-meteo.com/).

Quick reference for developers:

| Source | Used for | How far ahead | Notes |
|---|---|---|---|
| [FAA NAS Status](https://nasstatus.faa.gov/) `nasstatus.faa.gov/api/airport-status-information` | Ground stops, ground delay programs, arrival/departure delays, closures | Now | XML. Closures carry a time window and are checked against the date. Restrictions that only affect private or military flights are shown as info with 0 points |
| [NWS alerts](https://www.weather.gov/documentation/services-web-api) `api.weather.gov/alerts/active?point=` | Official warnings and advisories | ~0-7 days | Kept only if the alert's start/end covers the travel day in local time |
| [NWS forecast](https://www.weather.gov/documentation/services-web-api) `api.weather.gov/points/{lat},{lon}` → forecast | Day/night forecast text | ~7 days | Keyword and wind rules on the travel day's periods |
| [Open-Meteo](https://open-meteo.com/) forecast + geocoding | Numeric daily forecast; finding typed places | 16 days | US units requested (inches, mph) |

Considered but not built into the app yet: **BTS on-time statistics**, the US Bureau of
Transportation Statistics' record of how often past flights were late, by airport and month ("ORD
in December is late 28% of the time"). It is the natural next source for trips beyond the reach of
any forecast. Early work on a delay model from this data is in the `ml/` folder (see
`ml/PROJECT.md`); the app does not use it yet.

## Assumptions

- **People fly.** Each city maps to one main airport. Cities with several airports pick the main
  one (New York → JFK) and the page lists the others. Picking a specific airport, such as LaGuardia
  (LGA), overrides this.
- **A hand-made list of 37 major US airports.** Places not on the list are looked up with Open-Meteo
  and matched to the nearest listed airport, and the page says that it made this assumption.
- **"Today" means today at the departure airport**, in its own time zone.
- **Only the weather at the two ends of the trip.** Connecting flights, weather along the way, and
  airline-specific problems (crew shortages, IT outages, strikes) are not covered.
- **The FAA's live status is a snapshot of now.** It only counts for trips today and tomorrow.
- **The points in the rules are expert judgement,** set by hand rather than learned from past
  results. See "Before production" below.

## Where AI is used

**In the product:** only in `core/summarize.py`, and it is optional. The score, level, confidence
and actions are all worked out by the fixed rules first. The AI model is then given that finished
result and told not to change the level and to use only the evidence it was given; it only writes
the wording of the summary. If anything goes wrong (no key, no internet, the model declines), the
app uses the template summary instead. Why keep AI out of the decision: anyone can audit the rules
(the same input always gives the same score), it is cheap and fast (one small request), and the AI
can't invent weather that isn't there.

**Building it:** the prototype was built with Claude Code (Anthropic's coding agent) from my
design decisions: architecture, source choice, the rules-not-LLM scoring principle and the
confidence model. Claude wrote most of the code, the tests and this README, and I reviewed them.

## Before production

What would change to turn this prototype into a real service:

1. **A proper service in the middle:** put the same `core/` logic behind a web API built with
   FastAPI (a Python tool for building them), e.g. `POST /assess` returning the result as JSON.
   The Streamlit page, a Slack bot or an overnight batch job would then all be thin front ends to it.
2. **Shared memory of recent answers, and politeness to the sources:** today each copy of the app
   remembers recent answers on its own. A shared store (e.g. Redis) would let all copies share them,
   with a different freshness per source (FAA about 2 minutes, alerts about 5, forecasts 30 to 60).
   Also: combine identical requests, wait and retry sensibly when a source is busy, and follow the
   NWS's usage guidance with a real contact address in the name tag.
3. **Warn people before they ask:** a scheduled job that reads upcoming trips (with flight numbers)
   from the company's travel booking system and notifies the traveller and Ops whenever a trip's
   risk level changes.
4. **Flight-level data:** a paid flight status/schedule service to check the actual flight and any
   connections, plus airlines' "free rebooking" (waiver) notices.
5. **Measure and tune the rules:** record every assessment, compare it with what actually happened
   (BTS on-time data, cancellations), and tune the points and thresholds so the tool flags as many
   truly disrupted trips as possible (recall) without too many false alarms (precision). Today the
   numbers are expert guesses.
6. **History for far-off trips:** add BTS on-time records so trips beyond the forecast range get a
   seasonal "how often is this route late in December" estimate instead of "no data".
7. **Better data checks:** a full airport database (every commercial airport, with both its
   3-letter IATA code and 4-letter ICAO code), checks that each source's reply has the expected
   shape, and tests that raise an alarm when a provider changes its format.
8. **Monitoring:** proper logs, timing and error counts for each source, alerts to the team when a
   source keeps failing, and a status banner on the page.
9. **Security and access:** company single sign-on (SSO) in front of the app, passwords and keys
   kept in a secure vault, no personal data sent to the AI model, and a test set that checks the AI
   summary only states what the evidence says.
10. **More testing:** tests using recorded real replies from every source (more than the hand-made
    samples here), and scheduled tests against the live sources to catch changes early.
