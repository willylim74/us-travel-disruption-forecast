"""
history.py - STRETCH GOAL: "how often is this route usually late?"

The other sources tell us about RIGHT NOW (FAA) or the FORECAST (NWS,
Open-Meteo). This one asks a model trained on two years of real US flight
records (see ml/delay_model.ipynb) what USUALLY happens on this route, in
this month, on this day of the week.

HISTORY IS A "PRIOR", NOT A FORECAST
A prior is what you expect before you see today's evidence. Think of a
doctor who knows "flu is common in December": useful before any test
results arrive, but once the test is in, the test is what counts. So:

1. Far out (beyond the ~15-day weather forecasts) there is no live
   evidence at all. History is the best guess we have, so it earns points
   and the app says clearly that it is only a typical pattern.
2. Closer in, forecasts and FAA status cover the date. History is still
   shown as background ("this route is usually 31% late in December"),
   but it adds 0 points: today's evidence decides.
3. History never counts as "agreeing" with a live warning (see
   scoring.py). A usually-late route doesn't make today's storm more likely.

HOW IT ANSWERS "JFK -> SFO on a Sunday in January"
1. Look up the flights that usually run JFK -> SFO: which airlines, at
   which hours, and how many of each over the last 12 months of data
   (ml/model/flight_mix.csv).
2. Ask the model about each of those typical flights on a January Sunday.
3. Average the answers, giving busier flights more weight.

POINTS (only when it is scored, see 1. above)
"Normal" is the average late rate in the months the model learned from
(about 23.6%), stored with the model. At or below normal: 0 points. Every
10 percentage points above normal: +12 points, capped at 30. So history
alone can reach "Moderate" but never "High".

IF THE MODEL ISN'T THERE
The model files come from the notebook. If they are missing or can't be
loaded, this source says "skipped" and the rest of the app works as before.
"""
from __future__ import annotations

import csv
import json
import math
import os
from collections import defaultdict
from datetime import date
from functools import lru_cache
from pathlib import Path

from ..models import Airport, Signal, SourceResult
from .openmeteo import FORECAST_HORIZON_DAYS   # the last day any live forecast reaches

NAME = "Flight history model (BTS)"
LINK = "https://www.transtats.bts.gov/ONTIME/"
# Where the trained model lives. A setting can point elsewhere (the tests use this).
MODEL_DIR = Path(os.getenv("HISTORY_MODEL_DIR", Path(__file__).resolve().parents[2] / "ml" / "model"))

POINTS_PER_10PTS = 12     # points for every 10 percentage points above normal
MAX_POINTS = 30           # history alone can't make a trip worse than "Moderate"
TIME_OF_DAY_GAP = 0.08    # suggest an early flight if evenings are this much worse than mornings
PARTS_OF_DAY = {"morning (before noon)": range(0, 12), "afternoon (noon-5 PM)": range(12, 17),
                "evening (after 5 PM)": range(17, 24)}


class ModelUnavailable(Exception):
    """No usable trained model; the message becomes the 'skipped' note."""


@lru_cache(maxsize=2)   # load the files once, then reuse them for every request
def load(model_dir: Path):
    trees_file = model_dir / "delay_model_trees.joblib"
    if not trees_file.exists():
        raise ModelUnavailable("Historical model not trained yet (see ml/delay_model.ipynb).")
    try:
        import joblib       # these come with scikit-learn, which only this
        import sklearn      #   source needs, so we import them here
    except ImportError:
        raise ModelUnavailable("scikit-learn is not installed (pip install -r requirements.txt).")
    meta = json.loads((model_dir / "meta.json").read_text())
    # A saved model only loads reliably in the scikit-learn version that saved it.
    if sklearn.__version__.split(".")[:2] != meta["sklearn_version"].split(".")[:2]:
        raise ModelUnavailable(f"Model was saved with scikit-learn {meta['sklearn_version']}, "
                               f"but {sklearn.__version__} is installed.")
    trees = joblib.load(trees_file)
    mix: dict[tuple[str, str], list[tuple[str, int, int]]] = defaultdict(list)
    with open(model_dir / "flight_mix.csv", newline="") as f:
        for row in csv.DictReader(f):
            mix[(row["origin"], row["dest"])].append((row["airline"], int(row["hour"]), int(row["flights"])))
    return trees, meta, dict(mix)


def encode(row: dict, meta: dict) -> list[float]:
    """
    One flight -> the model's row of numbers, exactly as the notebook's
    CategoryCoder does it: an airport or airline becomes its position in the
    list learned during training, and a name it never saw becomes "missing"
    (NaN). The order of columns is meta["features"].
    """
    out = []
    for f in meta["features"]:
        if f in meta["categorical"]:
            names = meta["vocab"][f]
            out.append(float(names.index(row[f])) if row[f] in names else math.nan)
        else:
            out.append(float(row[f]))
    return out


def _dir(model_dir: Path | None) -> Path:
    # Read MODEL_DIR when called (not when this file loads), so tests can point it elsewhere.
    return Path(model_dir) if model_dir is not None else MODEL_DIR


def predict(rows: list[dict], model_dir: Path | None = None) -> list[float]:
    """The model's chance of "late" for each flight described in rows."""
    trees, meta, _ = load(_dir(model_dir))
    return [float(p) for p in trees.predict_proba([encode(r, meta) for r in rows])[:, 1]]


def predict_route(origin: str, dest: str, travel_date: date, model_dir: Path | None = None):
    """
    (chance late, {part of day: chance}, number of typical flights) for a route
    and date, or None if nobody flew this route nonstop in the data.
    """
    _, _, mix = load(_dir(model_dir))
    flights = mix.get((origin, dest))
    if not flights:
        return None
    rows = [{"origin": origin, "dest": dest, "airline": a, "month": travel_date.month,
             "dow": travel_date.weekday(), "hour": h} for a, h, _ in flights]
    chances = predict(rows, model_dir)
    weights = [n for _, _, n in flights]

    def weighted(pairs):
        total = sum(w for _, w in pairs)
        return sum(p * w for p, w in pairs) / total if total else None

    overall = weighted(list(zip(chances, weights)))
    by_part = {}
    for part, hours in PARTS_OF_DAY.items():
        avg = weighted([(p, w) for p, w, (_, h, _) in zip(chances, weights, flights) if h in hours])
        if avg is not None:
            by_part[part] = avg
    return overall, by_part, len(flights)


def points_for(chance: float, normal: float) -> int:
    above = max(0.0, chance - normal)
    return min(MAX_POINTS, round(above * 100 / 10 * POINTS_PER_10PTS))


def _severity_word(points: int) -> str:
    return "moderate" if points >= 15 else "minor" if points > 0 else "info"


def fetch(origin: Airport, dest: Airport, travel_date: date, days_out: int,
          model_dir: Path | None = None) -> SourceResult:
    model_dir = _dir(model_dir)
    try:
        answer = predict_route(origin.iata, dest.iata, travel_date, model_dir)
        _, meta, _ = load(model_dir)
    except ModelUnavailable as exc:
        return SourceResult(NAME, origin.iata, ok=True, link=LINK, skipped_reason=str(exc))
    if answer is None:
        return SourceResult(NAME, origin.iata, ok=True, link=LINK,
                            skipped_reason=f"No nonstop {origin.iata}-{dest.iata} flights in the BTS records.")
    chance, by_part, n = answer
    normal = meta["normal_late_rate"]
    live_coverage = days_out <= FORECAST_HORIZON_DAYS
    scored_pts = points_for(chance, normal)
    pts = 0 if live_coverage else scored_pts          # rule 2 in the notes at the top

    when = f"{travel_date:%B} {travel_date:%A}s"      # e.g. "January Sundays"
    compare = ("about average" if abs(chance - normal) < 0.02 else
               "worse than average" if chance > normal else "better than average")
    parts = ", ".join(f"{k} {v:.0%}" for k, v in by_part.items())
    detail = (f"Typically {chance:.0%} of {origin.iata}→{dest.iata} flights on {when} arrive 15+ minutes "
              f"late or are cancelled, {compare} (the usual rate is {normal:.0%}). By time of day: {parts}. "
              f"Estimated by a model trained on {meta['flights']:,} US flights ({meta['trained_on']}, BTS records), "
              f"averaged over the {n} usual airline and departure-time combinations on this route. "
              "This is a typical pattern, not a forecast: it knows nothing about this year's weather, and in a "
              "bad season it can be several points too low.")
    if live_coverage:
        detail += " Shown for background only (0 points): live forecasts cover this date, so they decide."

    hint = None
    morning, evening = by_part.get("morning (before noon)"), by_part.get("evening (after 5 PM)")
    if scored_pts > 0 and morning is not None and evening is not None and evening - morning >= TIME_OF_DAY_GAP:
        hint = (f"On {origin.iata}→{dest.iata}, morning flights are usually late less often "
                f"({morning:.0%}) than evening ones ({evening:.0%}). Prefer an early departure.")
    title = f"Usually {chance:.0%} late on {when}" + (" (background)" if live_coverage else " (typical pattern)")
    signal = Signal(NAME, origin.iata, "historical", title, detail, _severity_word(pts), pts, LINK,
                    action_hint=hint if not live_coverage else None)
    return SourceResult(NAME, origin.iata, ok=True, signals=[signal], link=LINK)
