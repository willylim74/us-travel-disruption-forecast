"""
dates.py - understand the travel date the way a person would type it.

People don't type "2026-12-06"; they type "tomorrow" or "Friday". This file
turns those words into a real calendar date. It needs to know what "today"
is, which the caller passes in (today at the origin airport's time zone).
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta

_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def parse_travel_date(text: str, today: date) -> date:
    t = text.strip().lower()

    # Simple words first.
    if t in ("today", "now", "tonight"):
        return today
    if t in ("tomorrow", "tmrw", "tmr"):
        return today + timedelta(days=1)   # timedelta = "a length of time"

    # "in 3 days". The pattern (\d+) means "one or more digits".
    m = re.fullmatch(r"in (\d+) days?", t)
    if m:
        return today + timedelta(days=int(m.group(1)))

    # A weekday name means the NEXT one ("friday" on a Friday = a week later).
    wd = t.replace("next ", "")
    if wd in _WEEKDAYS:
        delta = (_WEEKDAYS.index(wd) - today.weekday()) % 7 or 7
        return today + timedelta(days=delta)

    # Full dates in a few common formats, e.g. 2026-12-07, 12/07/2026, Dec 7 2026.
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%b %d %Y", "%B %d %Y"):
        try:
            return datetime.strptime(t.replace(",", ""), fmt).date()
        except ValueError:
            pass   # not this format; try the next one

    # Dates without a year, e.g. "12/07" or "Dec 7": assume the next time that
    # date comes around (so "Jan 3" typed in December means next January).
    for fmt in ("%m/%d", "%b %d", "%B %d"):
        try:
            # We add this year to the text before reading it (Python warns
            # about reading dates with no year), then adjust if it has passed.
            d = datetime.strptime(f"{t.replace(',', '')} {today.year}", fmt + " %Y").date()
            return d if d >= today else d.replace(year=today.year + 1)
        except ValueError:
            pass

    raise ValueError(f"Could not understand the date '{text}'. Try 'tomorrow' or 2026-12-07.")
