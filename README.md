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

**Plus a machine-learning extra (for trips more than 15 days away):** for trips too far away for any weather forecast (beyond about
15 days), a model trained on two years of real US flight records gives the route's *typical
pattern*, such as "usually 37% late on January Sundays", clearly labelled as a starting guess and
not a forecast. See [Stretch goal](#stretch-goal-typical-pattern-from-past-flights).

**Where to start reading:** [How to run it](#how-to-run-it) (2 minutes, then switch on Demo
mode), [How it works](#how-it-works), [Decisions and trade-offs](#decisions-and-trade-offs),
[Where AI is used](#where-ai-is-used) and [Before production](#before-production). The ML
[stretch goal](#stretch-goal-typical-pattern-from-past-flights) is a separate extra and can be
read last.

## How to run it

You need Python 3.12 or 3.13 installed (the versions it is tested on; 3.14 is not supported yet,
because the saved ML model is tied to one version of its library). In a terminal, from this folder:

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py          # opens the app in your browser at http://localhost:8501
pytest -q                     # runs the automatic checks (no internet needed)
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
Demo mode only knows the airports in the list: a typed-in city like "Boise" needs live mode,
because finding it means asking the internet.

**Optional AI-written summary (free, with Google Gemini):** with a Gemini API key, an AI model
writes the short summary paragraph. Without a key the app uses a fixed fill-in-the-blanks summary.
Nothing else changes: the AI never sets the score. Getting a key costs nothing and needs no credit
card:

1. Go to [Google AI Studio](https://aistudio.google.com/apikey) and sign in with a Google account.
2. Click **Create API key** and copy it.
3. Give it to the app in one of two ways:
   - for one terminal session: `export GEMINI_API_KEY=your-key` (on Windows PowerShell:
     `$env:GEMINI_API_KEY="your-key"`), then start the app; or
   - to keep it: create a file `.streamlit/secrets.toml` containing the line
     `GEMINI_API_KEY = "your-key"`. Git is set to ignore that file, so the key is never uploaded.

**Speed.** The AI never holds up the answer: the page shows the risk, actions and evidence at once
with the template summary, then swaps in the AI summary when it arrives. The app also asks for the
quickest model first, tells it to skip most of its "thinking" step, keeps the reply short, and
reuses a summary for 30 minutes when the same result comes up again.

The free tier has a daily limit on requests (Google shows yours in AI Studio), which a few test
trips won't come close to. If a model is busy, too slow or over its limit, the app tries the
next model on the list. Each model gets up to 60 seconds (set `SUMMARY_TIMEOUT_S`, in seconds, the
same way as the key to change it); after two such waits with no answer, it uses the template summary
and says why in small print under it. Note that on the free tier Google may use what you send to
improve its products; here that is only the finished risk result, no personal data.

Which model: the app tries `gemini-3.1-flash-lite` (the quickest), then `gemini-3.5-flash`, then `gemini-2.5-flash`
(all free), moving on whenever Google says a name doesn't exist, since Google renames models now
and then. To pick one yourself, set `SUMMARY_MODEL` the same way as the key (for example the line
`SUMMARY_MODEL = "gemini-3.5-flash"` in `.streamlit/secrets.toml`). To see the names your key can
use, run:
`python -c "from google import genai; [print(m.name) for m in genai.Client().models.list()]"`
(with `GEMINI_API_KEY` set in that terminal).

**Typical pattern from past flights** (a switch in the sidebar) is the [stretch goal](#stretch-goal-typical-pattern-from-past-flights):
a model trained on real US flight records. It is on whenever the trained model files are in
`ml/model/`, and the app works the same without them.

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
    A -. "stretch goal" .-> S5["Typical pattern from past flights<br/>model trained on BTS records"]

    S1 --> SIG["Signals<br/>every piece of evidence in one common format"]
    S2 --> SIG
    S3 --> SIG
    S4 --> SIG
    S5 -. "points only beyond<br/>the forecast range" .-> SIG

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
        history.py    stretch goal: how often this route is usually late (trained model)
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


| How far away the trip is | Confidence | Why                                                                                                                                                                                                                                        |
| ------------------------ | ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 0 to 2 days              | High       | Short-range forecasts are good, and the FAA's live status applies (in full today, at half weight tomorrow)                                                                                                                                 |
| 3 to 6 days              | Medium     | Both weather forecasts cover it, but they can still change                                                                                                                                                                                 |
| 7 to 15 days             | Low        | Only Open-Meteo forecasts this far ahead                                                                                                                                                                                                   |
| 16+ days                 | Very low   | No forecast reaches this far. The app shows the route's*typical pattern* from past flights, clearly labelled, or "Unknown (no forecast yet)" (never "Low") if there is no model or route data. Either way it gives the date to check again |

If any source fails to answer, confidence drops one step and the page names the missing source. A
source being down never crashes the app: the app simply works with what it has.

**Failing safe.** "No bad weather found" only means "Low" if the app could actually look. If every
weather source for one end of the trip failed (no internet, services down), the page shows
**"Unknown (can't assess)"** in place of a green "Low", confidence drops to Very low, and the first action
says to check weather.gov and the airline by hand. Evidence that *was* found still counts, so a
ground stop still shows as High, with a warning that the real risk may be higher.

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


| Source                                                                                                                  | Used for                                                                | How far ahead                                | Notes                                                                                                                                                         |
| ----------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- | -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [FAA NAS Status](https://nasstatus.faa.gov/) `nasstatus.faa.gov/api/airport-status-information`                         | Ground stops, ground delay programs, arrival/departure delays, closures | Now                                          | XML. Closures carry a time window and are checked against the date. Restrictions that only affect private or military flights are shown as info with 0 points |
| [NWS alerts](https://www.weather.gov/documentation/services-web-api) `api.weather.gov/alerts/active?point=`             | Official warnings and advisories                                        | ~0-7 days                                    | Kept only if the alert's start/end covers the travel day in local time                                                                                        |
| [NWS forecast](https://www.weather.gov/documentation/services-web-api) `api.weather.gov/points/{lat},{lon}` → forecast | Day/night forecast text                                                 | ~7 days                                      | Keyword and wind rules on the travel day's periods                                                                                                            |
| [Open-Meteo](https://open-meteo.com/) forecast + geocoding                                                              | Numeric daily forecast; finding typed places                            | 16 days                                      | US units requested (inches, mph)                                                                                                                              |
| [BTS On-Time Performance](https://www.transtats.bts.gov/ONTIME/) (stretch goal)                                         | How often a route is usually late                                       | Any date (a typical pattern, not a forecast) | Downloaded once to train a model in`ml/`; the app reads only the saved model, never the internet                                                              |

## Stretch goal: typical pattern from past flights

This part is extra, and separate from the main tool: the app works the same without it.

### What it does

The four sources above say what is happening **now** or in the **forecast**. This one says what
**usually** happens. It answers one question: *"On this route, in this month, on this day of the
week, how often are flights late?"*

For example, for **New York (JFK) → San Francisco (SFO) on a Sunday in January** it says:
"Usually 37% late on January Sundays". That compares with about 24% for a typical US flight, and it
adds that on this route evening flights are late far more often than morning ones (46% against 29%).

Why it is useful: weather forecasts stop at about 15 days. Before this addition, a trip further
away than that could only get "Not known yet". Now it gets an honest, clearly labelled best guess
from history, until the forecasts can see the date.

### How it works, step by step

**1. The data: two years of real flights.** The US Bureau of Transportation Statistics (BTS)
publishes a record of every flight by the big US airlines: when it was scheduled, when it arrived,
and whether it was cancelled. We downloaded 24 months (October 2024 to September 2026) and kept the
flights between the app's 37 airports, about 6 million of them.

**2. What counts as "late".** A flight is "late" if it arrived 15 or more minutes late (the
airline industry's standard), was cancelled, or was diverted to another airport. All three spoil a
trip in the same way.

**3. What the model gets to look at.** Only six things that are known when you book, months in
advance: where from, where to, the airline, the month, the day of the week, and the hour the flight
is scheduled to leave. It is never shown anything that is only known on the day (such as the
weather or the actual departure time), because that would be cheating: the model would look good
in testing and be useless for planning.

**4. The model: gradient boosting.** Think of a game of "20 questions" about a flight: *Is it in
the evening? Is it leaving from Newark? Is it July?* Each set of questions ends in a guess, such
as "flights like this are late 31% of the time". One such question tree is a rough guess. Gradient
boosting builds many small trees one after another, and each new tree concentrates on the
flights the earlier trees got most wrong. Added together, they give a much finer answer than any
single tree. It is a standard, well-tested method, and it automatically finds combinations, such
as "evening flights in summer are much worse", that a simple table would miss.

**5. Testing it fairly, with time.** A model must be tested on flights it has never seen, and for a
forecasting tool those should be *later* flights, the way it will be used. So the data was cut by
date into three parts:


| Part       | Months               | Used for                                                      |
| ---------- | -------------------- | ------------------------------------------------------------- |
| Training   | Oct 2024 to Mar 2026 | The model learns from these                                   |
| Validation | Apr to Jun 2026      | Comparing models and picking one                              |
| Test       | Jul to Sep 2026      | Locked away, used**once** at the very end for the final grade |

The score used is the **Brier score**: for each flight, take the predicted chance (say 0.3) and
what happened (1 if late, 0 if not), square the gap, and average over all flights. 0 is perfect;
lower is better. It rewards a model for giving *honest chances*, which matters here because the
app turns the chance into points.

**6. Picking the model by rules written in advance.** Before any model was tried, we wrote down
how the winner would be chosen, so the choice couldn't be bent to fit the results:

- The lowest Brier score on the validation months wins.
- It must beat both simple approaches: "the same average for every flight" and "the average for
  that route in that month".
- If a simpler model is within a hair of the best (a Brier gap under half a thousandth), the simpler one wins.
- The test months are opened once, and the result is reported as it is.

Four approaches were compared: the two simple averages, logistic regression (a simpler
statistical model), and gradient boosting. Gradient boosting won (0.174 against 0.175 for logistic
regression on validation). We then tried 20 other settings for it, and none did better than the
standard settings, so the standard settings were kept. The final model was trained again on
training plus validation months (5,290,027 flights, October 2024 to June 2026) before the one
test.

**7. The result on the locked-away test months.**


|                                                     | Brier score (95% range)   | How well it ranks flights (ROC AUC, 0.5 = guessing, 1 = perfect) |
| --------------------------------------------------- | ------------------------- | ---------------------------------------------------------------- |
| This model                                          | 0.1916 (0.1849 to 0.1977) | 0.704                                                            |
| Simpler model (logistic regression)                 | 0.1965                    | 0.679                                                            |
| Same guess for every flight (the average late rate) | 0.2162                    | 0.5                                                              |

So it beats both simpler approaches on flights it had never seen. The 95% range shows how much the
score could move by chance, from re-drawing the test days.

**8. From a route to one number.** A route has many flights a day. The app takes the usual mix
on that route (which airlines, at which hours, and how many of each over the last year), asks the
model about each one for the chosen month and weekday, and averages the answers, giving busier
flights more weight. It also averages mornings, afternoons and evenings separately.

**9. From a chance to points.** "Normal" is the average late rate of the flights the model learned
from: 23.6%. At or below normal the route gets 0 points. Above it, every 10 percentage points
adds 12 points, up to 30. Example: JFK → SFO on a January Sunday is 37% late, about 13 points above
normal, so 13 × 1.2 ≈ **16 points**. 30 is the cap, so history alone can make a trip
"Moderate" but never "High".

### How the app uses it: a starting guess, not a forecast

The model knows what usually happens, not what will happen this time. So it is treated as a
**starting guess** that live evidence replaces as soon as there is any:

- **Trip within about 15 days:** forecasts cover the date. The typical pattern is shown in the
  evidence list for background, marked "(background)", and adds **0 points**. Today's evidence
  decides.
- **Trip beyond 15 days:** there is no live evidence. The pattern's points count, the headline
  reads "Risk (typical pattern)", confidence stays at Very low, and the page gives the date to check
  again. If evenings on the route are clearly worse than mornings (8 points or more), it suggests an
  early flight.
- **Never counted as "agreeing".** A route that is often late doesn't make today's storm more
  likely, so history never adds the agreement bonus described in "How the score is worked out".
- **If the model files are missing** or a route had no nonstop flights in the data, this source is
  simply skipped and the app works as before. It can also be switched off in the sidebar.

The app never contacts BTS. It only reads the saved model in `ml/model/`. The code is in
`core/sources/history.py`.

### Limits, plainly

- **It under-predicts bad seasons.** In the test months 30.4% of flights were late, but the model
  expected 25.9%. It learns averages, and summer 2026 was worse than average. We reported this
  rather than adjusting the model after seeing the test.
- **It knows nothing about this year's weather**, holidays, strikes or airline troubles.
- **The data is two to three months old** when BTS publishes it, so the model needs re-training to
  stay current.
- **Route level only:** it doesn't know your exact flight number, and routes with no nonstop
  flights in the data get no estimate.
- **The model file only loads in the same version of scikit-learn** (the machine-learning library)
  that saved it, so that version is pinned in `requirements.txt`.

### Where to look, and how to re-train it

- **The full story** with every chart, number and decision: the notebook `ml/delay_model.ipynb`
  (GitHub shows it as a web page). The rules agreed before starting, and a log of every decision:
  `ml/PROJECT.md`.
- **Where it runs:** GitHub Actions (GitHub's free service that runs code on its own computers),
  using `.github/workflows/ml-run.yml`. It downloads the BTS data, runs the notebook, runs the
  tests, and saves the results back to the branch. To run it, open the repository's **Actions**
  tab, choose **ML run**, and press **Run workflow**. On your own computer, with
  [uv](https://docs.astral.sh/uv/) installed:

  ```bash
  uv sync --group ml                          # install the data-science tools
  uv run python -m ml.fetch_bts --months 24   # download the flight records (a few minutes)
  uv run python -m ml.build_notebook --execute  # run the notebook, save results and model
  ```
- **Re-training with newer months is a deliberate step, not a button.** The notebook protects the
  original result: it won't grade the test months twice, and it checks that the comparison numbers
  match the ones frozen on the first run. To train on newer data, first move the old
  `ml/outputs/` and `ml/model/` files aside (keep them for comparison), then run it again. The new
  run picks the newest 3 months as its test months and grades them once.
- **Automatic checks:** a test confirms the app's copy of the model gives exactly the notebook's
  predictions (on 200 saved flights), and another confirms the figures in this section match the
  saved results.

## Decisions and trade-offs

- **Who it is for decided the layout.** An Ops person checking a trip wants the answer in ten
  seconds and evidence they can defend if asked. So the page leads with one word (Low to Severe),
  a confidence and what to do, and puts every piece of evidence underneath with a link to check it.
- **Which sources.** Airport operations and weather at either end cause most trip disruption, so
  I picked the official, free, no-sign-up sources for both: the FAA for the airports, the NWS for
  official US weather, and Open-Meteo to reach past the NWS's 7 days and to cross-check it.
  Flight-level status (is *this* flight late?) would be the most useful next source, but the
  services that offer it need a sign-up and mostly charge, which the brief rules out.
- **Rules, not AI, for the score.** The same evidence always gives the same answer, every point
  traces back to one piece of evidence, and an AI model can't invent a storm. AI only words the
  summary, and is optional.
- **Worst signal, not a sum.** Two forecasts describing one storm would otherwise count it twice.
  Agreement between *different kinds* of evidence adds a small bonus instead.
- **Honest about what it doesn't know.** "Unknown" beyond the forecasts and
  when the sources fail, never a reassuring green "Low" in either case. A false all-clear is the
  most costly mistake this tool can make.
- **Streamlit for the screen, plain Python for the logic.** Streamlit was the fastest way to a
  working page. All the logic lives in `core/`, so a real web API (FastAPI) or a Slack bot could
  replace the page without touching it (see [Before production](#before-production)).
- **A list of 37 airports, not every airport.** Enough for the big routes in a prototype; typed-in
  cities still work by finding the nearest listed airport, and the page says when it did that.
- **Time and scope.** The core tool took about 1 hour. The ML stretch goal took another 3 hours. Final review of all code and UAT took another 2 hours. I decided to pursue the ML stretch goal because the sources are only able to forecast up to 15 days. Beyond 15 days and up to 30 days, I want to be able to give an indication to the Ops team for planning, based on HISTORICAL US flight data. The app is designed to work even with the ML part switched off.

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

**In this prototype app**

1. `core/summarize.py` (Optional, Google Gemini, free tier).
   The score, level, confidence and actions are all worked out by the fixed rules first. An LLM model (Gemini) is then given that finished result and told not to change the level and to use only the evidence it was given; it only writes the wording of the summary. If anything goes wrong (no key, no internet, free-tier limit reached), the app uses the template summary instead.
   Why keep AI out of the decision: anyone can audit the rules (the same input always gives the same score), it is cheap and fast (one small request), and the AI can't invent weather that isn't there.
2. The ML model for prediction beyond 15 days
   **The machine-learning model is a different kind of tool.** The [stretch goal](#stretch-goal-typical-pattern-from-past-flights) model is not a chatbot or a language model: it is a statistical model that learned numbers from actual past US flights, gives the same answer for the same question every time, and runs inside the app with no internet. Its points go through the same written-down scoring rules as every other source.

**Building this prototype app**
The app was built with Claude Code (Anthropic's coding agent) from my design decisions based on my own ML prompt playbook: architecture, source choice, the rules-not-LLM scoring principle and the confidence model. Based on good software development practices, each phase is gated with a checklist that Claude must fulfil and I must approve before continuing. I manually review all code generated by Claude to check for logic errors. I tested the prototype manually to detect bugs. Below are some examples of this process:

- **Airport dropdowns and a 30-day calendar**. The first version asked the user to type the route and date as free text. That made typos easy and left it unclear which places the app supported. I decided to switch to airport dropdowns for From and To, while still allowing a typed city, and a calendar limited to 30 days ahead. Claude Code built it. Reviewing it later, I found that typed cities like Boise caused an error in demo mode, because demo mode only knows its sample airports. I noted that in the README.
- **Dates beyond the sources 15-day forecast**. Initially, Claude Code added a calendar that a user can pick a date up to 15 days ahead because the sources' Weather forecasts only reach about 15 days. I asked Claude to allow up to 30 days calendar range selection. However, past 15 days, no source had anything to report, so the score came out as "Low". That reads like an all-clear when we actually knew nothing. I decided those dates must show "Not known yet" and never "Low". Later I made the decision to include a ML delay model fill that gap as a low-confidence starting guess.
- **ML delay model**. I paused Claude's first attempt at the ML model, which had only been tested on made-up data. I made it start over in phases based strictly on my prompt playbook, and it had to wait for my go-ahead at each one. The phases include Exploratory Data Analysis (EDA), data cleaning and processing, model training and hyperparameter tuning. I set the rules for picking a model before seeing results, data was time-split (not random split), and the model was scored on test data only once to avoid leakage. That test caught a real weakness: in a bad season 30% of flights were late, but the model predicted 26%. I kept it as a low-confidence starting guess, used only for dates beyond the weather forecast range (>15 days).
- **App shows "Low risk" when it is unable to connect to Internet**. A review I asked Claude to run against the brief found that, with no internet every source failed, yet the app still showed a green "Low, travel as planned". That's a dangerous false all-clear. It now says "Unknown (can't assess)" and tells the user to check manually, and a test covers it.
- **UI issues**. When I tested a live trip (JFK to Austin), the risk headline read "Can't as…" because the text was too big for its box. Claude's checks hadn't caught it, because the tests look at the logic, not how the page looks. I had it fixed: the headline now says "Unknown", the reason sits in the small label above it, and long text wraps instead of being cut off. It was checked at both desktop and phone widths.
- **Gemini timeouts**. When I ran the app live with my own key, the AI summary kept falling back to the template, and the small print showed "504 DEADLINE_EXCEEDED". It looked like Google was just slow. When I asked for a longer timeout, Claude dug into the Gemini library and found the real cause: the app's own 30-second wait limit was being passed to Google as Google's deadline. So the short limit we had chosen was what made Google give up. Each model now gets 60 seconds, which I can change in secrets.toml. If one model fails, the app tries the next one. I also noticed the AI made the page feel slow, so I decided the result should show straight away, with the AI summary added when it's ready.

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
6. **Keep the history model fresh:** re-run the notebook monthly as BTS publishes new data, add
   holidays as a feature, and watch for seasons that are worse than the training average.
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
