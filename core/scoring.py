"""
scoring.py - turn the evidence into one risk score, a level, a confidence
and a list of actions. Every rule is plain arithmetic you can read here.

WHY RULES AND NOT AI FOR THE SCORE?
An Ops team has to trust and defend the answer ("why did it say High?").
With rules, the same evidence always gives the same score, and every point
can be traced to one Signal. An AI model could be used to *explain* the
result (see summarize.py), but it never decides it.

THE RECIPE
1. For each end of the trip (origin, destination), take the WORST signal's
   points. We use the worst rather than adding everything up because the
   NWS forecast and Open-Meteo are often describing the same storm; adding
   them would count it twice.
2. Add a small bonus (+5 each, max +15) when OTHER independent kinds of
   evidence agree that something is wrong. Agreement = more believable.
   History (the "how often is this route usually late" model) never counts
   as agreeing: a usually-late route doesn't make today's storm more likely.
3. The trip score is the worse end, plus a quarter of the other end (bad
   weather at both ends is worse than at one), capped at 100.
4. Turn the number into a word: Low / Moderate / High / Severe.
"""
from __future__ import annotations

from .models import EndpointScore, Signal, SourceResult

CORROBORATION_MIN_POINTS = 15   # a signal must be at least this strong to count as "agreeing"
CORROBORATION_BONUS = 5
CORROBORATION_CAP = 15
NEVER_CORROBORATES = {"historical"}   # a typical pattern, not evidence about this particular day
OTHER_END_WEIGHT = 0.25

# Score -> level. Read as: "below 15 is Low, below 35 is Moderate, ..."
LEVELS = [(15, "Low"), (35, "Moderate"), (60, "High"), (101, "Severe")]


def endpoint_score(airport: str, signals: list[Signal]) -> EndpointScore:
    mine = [s for s in signals if s.airport == airport and s.points > 0]
    if not mine:
        return EndpointScore(airport, 0, None, 0)
    top = max(mine, key=lambda s: s.points)       # step 1: the worst piece of evidence
    # Step 2: count other *kinds* of evidence that agree (ops, alert, forecast).
    # We count categories, not sources, so two forecasts don't double up.
    agreeing = {s.category for s in mine
                if s.points >= CORROBORATION_MIN_POINTS and s.category != top.category
                and s.category not in NEVER_CORROBORATES}
    bonus = min(CORROBORATION_CAP, CORROBORATION_BONUS * len(agreeing))
    return EndpointScore(airport, min(100, top.points + bonus), top, len(agreeing))


def trip_score(origin: EndpointScore, dest: EndpointScore) -> int:
    hi, lo = max(origin.score, dest.score), min(origin.score, dest.score)   # step 3
    return min(100, round(hi + OTHER_END_WEIGHT * lo))


def level_for(score: int) -> str:
    for upper, name in LEVELS:                                             # step 4
        if score < upper:
            return name
    return "Severe"


# ------------------------------------------------------------- CONFIDENCE
# Confidence answers a different question from risk: "how much should you
# trust this answer?" It depends on how far away the trip is (forecasts get
# less accurate with time) and on whether all the sources answered.
_CONF_ORDER = ["Very low", "Low", "Medium", "High"]


def confidence_for(days_out: int, sources: list[SourceResult]) -> tuple[str, list[str]]:
    reasons = []
    if days_out <= 2:
        level = "High"
        reasons.append("Trip is within 2 days: forecasts are reliable" +
                       (" and live FAA status applies." if days_out <= 1 else "."))
    elif days_out <= 6:
        level = "Medium"
        reasons.append(f"Trip is {days_out} days out: forecasts can still change.")
    elif days_out <= 15:
        level = "Low"
        reasons.append(f"Trip is {days_out} days out: only a long-range forecast (Open-Meteo) is available.")
    else:
        level = "Very low"
        reasons.append(f"Trip is {days_out} days out: beyond every forecast. Re-check once the date is within about 15 days.")
        if any(s.category == "historical" for r in sources for s in r.signals):
            reasons.append("Only the typical pattern from past flights applies; it can't see this year's weather.")

    failed = sorted({f"{s.source} ({s.airport})" for s in sources if not s.ok})
    if failed:
        # Each step down the list = one level less confident.
        level = _CONF_ORDER[max(0, _CONF_ORDER.index(level) - 1)]
        reasons.append("Some sources did not respond, so evidence may be missing: " + ", ".join(failed) + ".")
    return level, reasons


# ------------------------------------------------------------ BLIND SPOTS
# "No bad weather found" only means "Low risk" if we actually managed to
# LOOK at the weather. If every weather source for an airport failed (the
# internet is down, the services are busy), we found nothing because we
# saw nothing. Calling that "Low, travel as planned" would be the most
# dangerous mistake this tool could make, so we check for it explicitly.
WEATHER_SOURCES = {"NWS Alerts", "NWS Forecast", "Open-Meteo"}
UNKNOWN = "Unknown"   # the level we show when we couldn't look


def unchecked_airports(airports: list[str], sources: list[SourceResult]) -> list[str]:
    """Airports where weather sources were due to check the date, but none answered.

    A source that was skipped on purpose (the date is beyond its range) was
    never due to check, so it doesn't count either way. Beyond every
    forecast range nothing is due, and the page already says "Unknown (no forecast yet)".
    """
    blind = []
    for ap in airports:
        due = [r for r in sources if r.airport == ap and r.source in WEATHER_SOURCES
               and not (r.ok and r.skipped_reason)]
        if due and not any(r.ok for r in due):
            blind.append(ap)
    return blind


def blind_spot_warning(blind: list[str]) -> str:
    return (f"Live weather for {' and '.join(blind)} could not be checked, so this is NOT an all-clear. "
            "Check weather.gov and the airline's flight status yourself before travel, or try again shortly.")


# ---------------------------------------------------------------- ACTIONS
# A standard playbook per risk level, then specific advice from the evidence.
PLAYBOOK = {
    "Low": ["No action needed. Travel as planned."],
    "Moderate": [
        "Turn on flight-status alerts in the airline app.",
        "Avoid tight connections (allow 90+ minutes) and leave extra time to reach the airport.",
    ],
    "High": [
        "Check the airline for a weather waiver: many allow a free change to an earlier or later flight.",
        "Prefer the earliest flight of the day (delays build up as the day goes on).",
        "Tell the traveller's manager or meeting host the trip may slip; have a remote-meeting fallback.",
    ],
    "Severe": [
        "Strongly consider moving the trip, or rerouting via another airport.",
        "Contact the travel desk / airline now, before rebooking options sell out.",
        "Do not head to the airport until the flight is confirmed as operating.",
    ],
}


def actions_for(level: str, signals: list[Signal], days_out: int) -> list[str]:
    acts = list(PLAYBOOK[level])
    # Add each signal's own advice (worst first), without repeats.
    for s in sorted(signals, key=lambda s: -s.points):
        if s.action_hint and s.action_hint not in acts:
            acts.append(s.action_hint)
    if days_out > 6 and level != "Low":
        acts.append("This is a long-range outlook: re-run the check 2-3 days before travel before changing bookings.")
    return acts
