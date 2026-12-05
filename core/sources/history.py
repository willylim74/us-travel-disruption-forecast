"""
history.py - STRETCH GOAL: "how often is this route usually late?"

This source is different from the others. FAA, NWS and Open-Meteo tell us
about RIGHT NOW or the FORECAST. This one asks a model trained on about two
years of real US flight records (see the ml/ folder) what normally happens
on this route, in this month, on this day of the week.

Its big advantage: it works for ANY date. For a trip four weeks away, when
every forecast has run out, it is the only evidence we have.

HOW IT ANSWERS A QUESTION LIKE "JFK -> SFO on Sunday Dec 6"
1. Look up the flights that usually run JFK -> SFO: which airlines, at which
   hours, and how many of each (ml/model/flight_mix.csv).
2. Ask the model about each of those typical flights on a December Sunday.
3. Average the answers, giving busier flights more weight. That's our
   "chance a typical flight on this route is late".
4. Turn that chance into points, like every other source, so the scoring
   rules in scoring.py don't need to change at all.

HOW MANY POINTS?
On average about 1 in 5 US flights arrives late, so a 20% chance is
"normal" and earns 0 points. Every 10 percentage points above that earns
12 points, capped at 30. So a route that's late 1 in 3 times (33%) adds
about 16 points ("Moderate" on its own), and history ALONE can never push
a trip to "High". That needs real evidence such as a storm or a ground stop.

IF THE MODEL ISN'T THERE
The model files are built by a separate training step. If they are missing,
or can't be loaded, this source politely says "skipped" and the rest of the
app works exactly as before. It never lowers the confidence rating.
"""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from datetime import date
from functools import lru_cache
from pathlib import Path

from ..models import Airport, Signal, SourceResult

NAME = "Flight history model (BTS)"
LINK = "https://www.transtats.bts.gov/ONTIME/"
# Where the trained model lives. A setting can point elsewhere (the tests use this).
MODEL_DIR = Path(os.getenv("HISTORY_MODEL_DIR", Path(__file__).resolve().parents[2] / "ml" / "model"))

NORMAL_RATE = 0.20       # roughly the national average: no extra risk at or below this
POINTS_PER_10PCT = 12    # points added for every 10 percentage points above normal
MAX_POINTS = 30          # history alone can't make a trip worse than "Moderate"
TIME_OF_DAY_GAP = 0.08   # suggest an earlier flight if evenings are this much worse than mornings

# Departure hours grouped into parts of the day, for the "fly early" advice.
PARTS_OF_DAY = {"morning (before noon)": range(0, 12), "afternoon (12-5 PM)": range(12, 17),
                "evening (after 5 PM)": range(17, 24)}


class ModelUnavailable(Exception):
    """Raised when there's no usable trained model; the reason becomes the 'skipped' note."""


@lru_cache(maxsize=2)   # load the files once, then reuse them for every request
def _load(model_dir: Path):
    if not (model_dir / "delay_model.joblib").exists():
        raise ModelUnavailable("Historical model not trained yet (optional stretch goal, see README).")
    try:
        import joblib       # these come with scikit-learn, which only this
        import sklearn      #   optional source needs, so we import them here
    except ImportError:
        raise ModelUnavailable("scikit-learn is not installed (pip install -r requirements.txt).")
    meta = json.loads((model_dir / "meta.json").read_text())
    # A saved model is only guaranteed to load in the scikit-learn version
    # that saved it. Compare the first two parts of the version, e.g. "1.9".
    if sklearn.__version__.split(".")[:2] != meta["sklearn_version"].split(".")[:2]:
        raise ModelUnavailable(f"Model was saved with scikit-learn {meta['sklearn_version']} but "
                               f"{sklearn.__version__} is installed.")
    model = joblib.load(model_dir / "delay_model.joblib")
    # route (origin, dest) -> list of (airline, hour, number of flights)
    mix: dict[tuple[str, str], list[tuple[str, int, int]]] = defaultdict(list)
    with open(model_dir / "flight_mix.csv", newline="") as f:
        for row in csv.DictReader(f):
            mix[(row["origin"], row["dest"])].append((row["airline"], int(row["hour"]), int(row["flights"])))
    return model, meta, dict(mix)


def predict_route(origin: str, dest: str, travel_date: date, model_dir: Path = MODEL_DIR):
    """
    Return (overall chance late, {part of day: chance late}, number of typical flights),
    or None if nobody flies this route nonstop in our records.
    """
    from ml.features import encode_row   # the SAME translation the model was trained with
    model, meta, mix = _load(model_dir)
    flights = mix.get((origin, dest))
    if not flights:
        return None
    rows = [encode_row(origin, dest, airline, travel_date.month, travel_date.weekday(), hour, meta["vocab"])
            for airline, hour, _ in flights]
    chances = model.predict_proba(rows)[:, 1]     # column 1 = the chance of "late"
    weights = [n for _, _, n in flights]

    def weighted_average(pairs):
        total = sum(w for _, w in pairs)
        return sum(p * w for p, w in pairs) / total if total else None

    overall = weighted_average(list(zip(chances, weights)))
    by_part = {}
    for part, hours in PARTS_OF_DAY.items():
        avg = weighted_average([(p, w) for p, w, (_, h, _) in zip(chances, weights, flights) if h in hours])
        if avg is not None:
            by_part[part] = avg
    return float(overall), by_part, len(flights)


def points_for(chance: float) -> int:
    above_normal = max(0.0, chance - NORMAL_RATE)
    return min(MAX_POINTS, round(above_normal * 100 / 10 * POINTS_PER_10PCT))


def _severity_word(points: int) -> str:
    return "moderate" if points >= 15 else "minor" if points > 0 else "info"


def fetch(origin: Airport, dest: Airport, travel_date: date, model_dir: Path = MODEL_DIR) -> SourceResult:
    try:
        answer = predict_route(origin.iata, dest.iata, travel_date, model_dir)
    except ModelUnavailable as exc:
        return SourceResult(NAME, origin.iata, ok=True, link=LINK, skipped_reason=str(exc))
    if answer is None:
        return SourceResult(NAME, origin.iata, ok=True, link=LINK,
                            skipped_reason=f"No nonstop {origin.iata}-{dest.iata} flights in the BTS records.")
    chance, by_part, n = answer
    _, meta, _ = _load(model_dir)
    pts = points_for(chance)
    when = f"{travel_date:%B} {travel_date:%A}s"          # e.g. "December Sundays"
    parts = ", ".join(f"{k} {v:.0%}" for k, v in by_part.items())
    detail = (f"A model trained on {meta['flights']:,} real flights ({meta['data_from']} to {meta['data_to']}, "
              f"US BTS records) estimates that {chance:.0%} of {origin.iata}→{dest.iata} flights on "
              f"{when} arrive 15+ minutes late or are cancelled. That's averaged over the {n} usual "
              f"airline and departure-time combinations on this route, busier ones counting more. "
              f"The average across all our airports is {meta['overall_late_rate']:.0%}. "
              f"By time of day: {parts}. This is a seasonal pattern, not a forecast: it knows nothing "
              f"about this week's weather.")

    hint = None
    morning, evening = by_part.get("morning (before noon)"), by_part.get("evening (after 5 PM)")
    # Only give advice when the route is riskier than normal; otherwise it's just noise.
    if pts > 0 and morning is not None and evening is not None and evening - morning >= TIME_OF_DAY_GAP:
        hint = (f"On {origin.iata}→{dest.iata}, morning flights are historically late less often "
                f"({morning:.0%}) than evening ones ({evening:.0%}). Prefer an early departure.")
    signal = Signal(NAME, origin.iata, "historical", f"Historically {chance:.0%} late on {when}",
                    detail, _severity_word(pts), pts, LINK, action_hint=hint)
    return SourceResult(NAME, origin.iata, ok=True, signals=[signal], link=LINK)
