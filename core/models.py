"""
models.py - the "nouns" of the program.

Every outside source speaks its own language: the FAA sends XML, the weather
services send JSON with different field names. If the rest of the program
had to understand all of those formats, it would become a tangle.

So we do what a translator does: each source's reply is converted into the
SAME simple shape, called a Signal. After that point, nothing else in the
program needs to know where a Signal came from in order to score it.

A "dataclass" (the @dataclass line) is Python shorthand for "a simple
record with named fields", a bit like one row in a spreadsheet.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional


@dataclass(frozen=True)  # frozen = this record can't be changed after creation
class Airport:
    """One airport we know about."""

    iata: str    # the 3-letter code on your luggage tag, e.g. "JFK"
    name: str    # full name, e.g. "John F. Kennedy Intl"
    city: str
    state: str
    lat: float   # latitude and longitude: where the airport is on the map.
    lon: float   #   The weather services need these to find the forecast.
    tz: str      # time zone, e.g. "America/New_York", so "today" means
                 #   today *at that airport*, not today wherever the server is.


@dataclass
class Signal:
    """
    ONE piece of evidence, from ONE source, about ONE airport.

    Example: "FAA says there is a ground stop at SFO right now."

    The most important field is `points`: how much this piece of evidence
    adds to the risk score (0 = nothing, 100 = as bad as it gets). The
    scoring rules only look at points. Every other field exists so that a
    human can read the evidence and check it for themselves.
    """

    source: str            # who told us, e.g. "FAA NAS Status"
    airport: str           # which airport it is about, e.g. "SFO"
    category: str          # what kind of evidence it is:
                           #   "airport_ops"      = the airport/air traffic system itself
                           #   "weather_alert"    = an official warning from the weather service
                           #   "weather_forecast" = a forecast we read and judged ourselves
                           #   "historical"       = what usually happens on this route (stretch goal,
                           #                        see sources/history.py); never "agrees" with others
    title: str             # short label for the screen, e.g. "Ground stop in effect"
    detail: str            # the facts behind the label, in plain words
    severity: str          # a word version of points: info / minor / moderate / major / severe
    points: int            # the number the scoring rules use (0-100)
    link: str              # a web page where a person can verify this
    observed_at: Optional[datetime] = None   # when the source published it
    valid_from: Optional[datetime] = None    # when it starts to apply...
    valid_to: Optional[datetime] = None      # ...and when it stops
    action_hint: Optional[str] = None        # advice this evidence suggests, if any


@dataclass
class SourceResult:
    """
    What happened when we asked ONE source about ONE airport.

    We keep this even when the source fails, because "the FAA website did
    not answer" is itself useful information: it lowers how confident we
    should be in the final answer.
    """

    source: str
    airport: str
    ok: bool                                   # True = we got an answer
    signals: list[Signal] = field(default_factory=list)  # the evidence found (may be empty = all clear)
    error: Optional[str] = None                # if ok is False: what went wrong
    skipped_reason: Optional[str] = None       # e.g. "date is beyond this source's forecast range"
    link: str = ""


@dataclass
class EndpointScore:
    """The risk score for one end of the trip (the origin or the destination)."""

    airport: str
    score: int
    top_signal: Optional[Signal]   # the single worst piece of evidence there
    corroborating: int             # how many OTHER sources agree something is wrong


@dataclass
class Assessment:
    """The finished answer handed back to the screen. Everything the user sees is in here."""

    origin: Airport
    destination: Airport
    travel_date: date
    days_out: int                   # 0 = today, 1 = tomorrow, ...
    score: int                      # 0-100 overall risk score
    level: str                      # the score in words: Low | Moderate | High | Severe,
                                    #   or Unknown when the weather couldn't be checked (see below)
    confidence: str                 # how much to trust it: High | Medium | Low | Very low
    confidence_reasons: list[str]   # why we chose that confidence
    actions: list[str]              # what the traveller should do
    signals: list[Signal]           # all the evidence, worst first
    sources: list[SourceResult]     # which sources answered and which did not
    endpoint_scores: list[EndpointScore]
    resolution_notes: list[str]     # assumptions we made, e.g. "'NYC' mapped to JFK"
    unchecked_airports: list[str] = field(default_factory=list)  # airports whose weather no source could check
    summary: str = ""               # a short paragraph for humans
    summary_by: str = "template"    # who wrote it: "template" (fixed wording) or an AI model's name
    summary_note: str = ""          # if AI was asked for but not used, the reason why
    generated_at: Optional[datetime] = None
