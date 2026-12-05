"""
faa.py - the FAA's live airport status (National Airspace System status).

WHAT IT IS: the Federal Aviation Administration publishes, for free and
with no sign-up, what is happening at US airports *right now*:
  - Ground stop:          planes headed to that airport are held on the ground.
                          The most serious kind of disruption.
  - Ground delay program: planes are released slowly, with an average delay.
  - Arrival/departure delays: general delays and whether they are growing.
  - Closures:             the airport (or part of it) is closed for a time window.

IMPORTANT LIMIT: this is a picture of NOW, not a forecast. So:
  - travel today     -> full weight
  - travel tomorrow  -> half weight ("this may still be going on")
  - 2+ days away     -> not counted (only closures with dates are checked)

The FAA replies in XML (a tag-based format like <ARPT>SFO</ARPT>), which we
read with Python's built-in XML reader.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import date, datetime, timezone
from typing import Optional

from ..http import SourceError, get_text
from ..models import Signal, SourceResult

NAME = "FAA NAS Status"
URL = "https://nasstatus.faa.gov/api/airport-status-information"   # machine-readable feed
HUMAN_LINK = "https://nasstatus.faa.gov/"                           # page a person can check

# --- The scoring rules for this source, in one place so they are easy to review ---
POINTS_GROUND_STOP = 70
POINTS_CLOSURE = 80
POINTS_GDP = {"avg_90_plus": 55, "avg_45_plus": 45, "other": 30}    # ground delay program
POINTS_DELAYS = {"max_60_plus": 35, "max_30_plus": 20, "other": 10}


def _minutes(text: str) -> int:
    """Read FAA wording like '1 hour and 3 minutes' and return 63."""
    t = (text or "").lower()
    h = re.search(r"(\d+)\s*hour", t)
    m = re.search(r"(\d+)\s*min", t)
    return (int(h.group(1)) * 60 if h else 0) + (int(m.group(1)) if m else 0)


def _closure_time(text: str, ref_year: int) -> Optional[datetime]:
    """Read 'Dec 05 at 14:15 UTC.' into a real date and time. The FAA leaves
    out the year, so we borrow it from when the feed was published."""
    m = re.search(r"([A-Z][a-z]{2}) (\d{1,2}) at (\d{1,2}):(\d{2})", text or "")
    if not m:
        return None
    try:
        return datetime.strptime(f"{m.group(1)} {m.group(2)} {ref_year} {m.group(3)}:{m.group(4)}",
                                 "%b %d %Y %H:%M").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _is_full_closure(reason: str) -> bool:
    """
    Closures come as NOTAMs (Notices to Air Missions), written in pilot
    shorthand. "AD AP CLSD" means "aerodrome closed". But many entries only
    restrict private planes ("GA", "PPR" = prior permission required) or
    military aircraft ("VTOL"). Those don't affect someone on an airline, so
    we show them as information but give them zero points.
    """
    r = (reason or "").upper()
    limited = ("PPR", "TRANSIENT", "GA ", "VTOL", "EXC SKED", "EXC SCHEDULED", "NON-SKED", "NONSKED")
    return "CLSD" in r and not any(x in r for x in limited)


def parse(xml_text: str, airports: list[str], travel_date: date, today: date) -> dict[str, list[Signal]]:
    """Turn the FAA's XML into Signals, but only for the airports on this trip."""
    root = ET.fromstring(xml_text)

    # When did the FAA last update the feed? Shown to the user as a timestamp.
    updated_txt = (root.findtext("Update_Time") or "").strip()
    try:
        updated = datetime.strptime(updated_txt, "%a %b %d %H:%M:%S %Y GMT").replace(tzinfo=timezone.utc)
    except ValueError:
        updated = None

    # How much do "right now" delays matter for this travel date? (see top of file)
    days_out = (travel_date - today).days
    live_weight = 1.0 if days_out <= 0 else 0.5 if days_out == 1 else 0.0

    out: dict[str, list[Signal]] = {a: [] for a in airports}

    # Walk through every element in the XML. Any element that has an <ARPT>
    # child is an entry about one airport; its tag name tells us what kind.
    for el in root.iter():
        arpt = (el.findtext("ARPT") or "").strip().upper()
        if arpt not in out:          # not one of our two airports: skip it
            continue
        reason = (el.findtext("Reason") or "").strip()
        tag = el.tag
        sig: Optional[Signal] = None

        # --- Ground stop: <Program> entries inside the ground stop list ---
        if tag in ("Program", "Ground_Stop") and el.find("End_Time") is not None:
            end = (el.findtext("End_Time") or "").strip()
            pts = round(POINTS_GROUND_STOP * live_weight)
            if pts:
                sig = Signal(NAME, arpt, "airport_ops", "Ground stop in effect",
                             f"Reason: {reason or 'n/a'}. Expected end: {end or 'n/a'}.",
                             "severe", pts, HUMAN_LINK, observed_at=updated,
                             action_hint=f"Flights to/from {arpt} are being held. Confirm your flight status before leaving for the airport.")

        # --- Ground delay program: scored by the average delay ---
        elif tag == "Ground_Delay":
            avg, mx = _minutes(el.findtext("Avg") or ""), _minutes(el.findtext("Max") or "")
            base = (POINTS_GDP["avg_90_plus"] if avg >= 90 else
                    POINTS_GDP["avg_45_plus"] if avg >= 45 else POINTS_GDP["other"])
            pts = round(base * live_weight)
            if pts:
                sig = Signal(NAME, arpt, "airport_ops", "Ground delay program",
                             f"Reason: {reason or 'n/a'}. Average delay {avg} min, max {mx} min.",
                             "major" if base >= 45 else "moderate", pts, HUMAN_LINK, observed_at=updated,
                             action_hint="Expect departure delays; avoid tight connections.")

        # --- General arrival/departure delays: scored by the worst delay ---
        elif tag == "Delay" and el.find("Arrival_Departure") is not None:
            parts, worst = [], 0
            for ad in el.findall("Arrival_Departure"):
                lo, hi = _minutes(ad.findtext("Min") or ""), _minutes(ad.findtext("Max") or "")
                worst = max(worst, hi)
                trend = (ad.findtext("Trend") or "").strip() or "trend n/a"
                parts.append(f"{ad.get('Type', 'Delay')}: {lo}-{hi} min ({trend})")
            base = (POINTS_DELAYS["max_60_plus"] if worst >= 60 else
                    POINTS_DELAYS["max_30_plus"] if worst >= 30 else POINTS_DELAYS["other"])
            pts = round(base * live_weight)
            if pts:
                sig = Signal(NAME, arpt, "airport_ops", "Arrival/departure delays",
                             f"Reason: {reason or 'n/a'}. " + "; ".join(parts),
                             "moderate" if base >= 20 else "minor", pts, HUMAN_LINK, observed_at=updated)

        # --- Closure: only counts if its time window covers the travel date ---
        elif tag == "Airport" and el.find("Reopen") is not None:
            ref_year = (updated or datetime.now(timezone.utc)).year
            start = _closure_time(el.findtext("Start") or "", ref_year)
            reopen = _closure_time(el.findtext("Reopen") or "", ref_year)
            if start and reopen and reopen < start:      # e.g. Dec 30 -> Jan 2: reopens next year
                reopen = reopen.replace(year=reopen.year + 1)
            overlaps = True                               # if we can't read the dates, assume it matters
            if start and reopen:
                overlaps = start.date() <= travel_date <= reopen.date()
                if updated and reopen < updated:          # already over (stale entry left in the feed)
                    overlaps = False
            full = _is_full_closure(reason)
            if overlaps:
                window = (f" Window: {start:%b %d %H:%M} to {reopen:%b %d %H:%M} UTC." if start and reopen else "")
                sig = Signal(NAME, arpt, "airport_ops",
                             "Airport closed" if full else "Restriction for non-airline flights",
                             f"NOTAM: {reason[:220]}.{window}",
                             "severe" if full else "info", POINTS_CLOSURE if full else 0, HUMAN_LINK,
                             observed_at=updated, valid_from=start, valid_to=reopen,
                             action_hint=(f"{arpt} is closed during your travel window. Rebook or route via another airport."
                                          if full else None))
        if sig:
            out[arpt].append(sig)
    return out


def fetch(airports: list[str], travel_date: date, today: date) -> list[SourceResult]:
    """Ask the FAA once (one feed covers every airport) and split the answer per airport."""
    try:
        xml_text = get_text(URL)
        by_ap = parse(xml_text, airports, travel_date, today)
    except (SourceError, ET.ParseError) as exc:
        # The FAA is down or sent something unreadable. Don't crash: report it.
        return [SourceResult(NAME, a, ok=False, error=str(exc), link=HUMAN_LINK) for a in airports]
    note = None
    if (travel_date - today).days >= 2:
        note = "Live status only: current delays are not scored for a date 2+ days away (closures are still checked)."
    return [SourceResult(NAME, a, ok=True, signals=by_ap[a], link=HUMAN_LINK, skipped_reason=note) for a in airports]
