"""
assess.py - the conductor. One function, assess_trip(), runs the whole
pipeline from "New York -> San Francisco, tomorrow" to a finished Assessment:

  1. Resolve the two places to airports          (airports.py)
  2. Work out the travel date and "days out"     (dates.py)
  3. Ask every source, all at the same time      (sources/)
     including the optional history model         (sources/history.py)
  4. Score the evidence                           (scoring.py)
  5. Optionally write a summary paragraph         (summarize.py)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from typing import Optional, Union
from zoneinfo import ZoneInfo

from . import scoring
from .airports import resolve
from .dates import parse_travel_date
from .models import Assessment, SourceResult
from .sources import faa, history, nws, openmeteo
from .summarize import summarize


def assess_trip(origin: str, destination: str, when: Union[str, date],
                today: Optional[date] = None, use_llm: bool = True,
                use_history: bool = True) -> Assessment:
    # --- Step 1: places -> airports -------------------------------------
    o_ap, o_note = resolve(origin)
    d_ap, d_note = resolve(destination)
    notes = [n for n in (o_note, d_note) if n]
    if o_ap.iata == d_ap.iata:
        raise ValueError("Origin and destination resolve to the same airport.")

    # --- Step 2: the date -------------------------------------------------
    # "Today" is measured at the origin airport, e.g. still Friday in LA
    # when it's already Saturday morning in UTC.
    if today is None:
        today = datetime.now(ZoneInfo(o_ap.tz)).date()
    travel_date = when if isinstance(when, date) else parse_travel_date(when, today)
    days_out = (travel_date - today).days
    if days_out < 0:
        raise ValueError("That date is in the past.")

    # --- Step 3: ask all sources in parallel ------------------------------
    # Each request mostly waits on the network, so running them side by
    # side (threads) makes the whole check take about as long as the
    # slowest single source, instead of the sum of all of them.
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(faa.fetch, [o_ap.iata, d_ap.iata], travel_date, today)]
        for ap in (o_ap, d_ap):
            jobs.append(pool.submit(nws.fetch_alerts, ap, travel_date, days_out))
            jobs.append(pool.submit(nws.fetch_forecast, ap, travel_date, days_out))
            jobs.append(pool.submit(openmeteo.fetch, ap, travel_date, days_out))
        if use_history:   # the typical pattern for the route, filed under the origin airport
            jobs.append(pool.submit(history.fetch, o_ap, d_ap, travel_date, days_out))
        sources: list[SourceResult] = []
        for job in jobs:
            r = job.result()
            sources.extend(r if isinstance(r, list) else [r])   # FAA returns one result per airport

    signals = [s for r in sources for s in r.signals]
    signals.sort(key=lambda s: -s.points)                         # worst evidence first

    # --- Step 4: score ----------------------------------------------------
    o_score = scoring.endpoint_score(o_ap.iata, signals)
    d_score = scoring.endpoint_score(d_ap.iata, signals)
    score = scoring.trip_score(o_score, d_score)
    level = scoring.level_for(score)
    confidence, conf_reasons = scoring.confidence_for(days_out, sources)
    actions = scoring.actions_for(level, signals, days_out)

    # Blind spots: if we couldn't see the weather at one end of the trip,
    # "nothing found" means "nothing seen", not "safe". Evidence we DID
    # find still counts (a ground stop is still a ground stop), but a
    # "Low" becomes "Unknown", confidence drops to the bottom, and the
    # first action tells the reader to check by hand.
    unchecked = scoring.unchecked_airports([o_ap.iata, d_ap.iata], sources)
    if unchecked:
        if level == "Low":
            level = scoring.UNKNOWN
            actions = []   # drop "No action needed. Travel as planned."
        actions = [scoring.blind_spot_warning(unchecked)] + actions
        confidence = "Very low"
        conf_reasons.append("No weather source answered for " + " and ".join(unchecked) +
                            ", so a storm there would be missed.")

    result = Assessment(
        origin=o_ap, destination=d_ap, travel_date=travel_date, days_out=days_out,
        score=score, level=level, confidence=confidence, confidence_reasons=conf_reasons,
        actions=actions, signals=signals, sources=sources,
        endpoint_scores=[o_score, d_score], resolution_notes=notes, unchecked_airports=unchecked,
        generated_at=datetime.now(timezone.utc),
    )

    # --- Step 5: words for humans (AI optional, never changes the score) ---
    result.summary, result.summary_by, result.summary_note = summarize(result, use_llm=use_llm)
    return result
