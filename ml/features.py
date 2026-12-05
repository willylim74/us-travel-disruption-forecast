"""
features.py - turn flight records into numbers a model can read.

A machine-learning model only understands numbers. It can't read "JFK" or
"Delta". So before training (and again every time the app asks a
question) we translate each flight into a short row of numbers called
"features". The answer we want the model to learn is called the "label".

    Features (what we know BEFORE the flight):
        origin    which airport it leaves from        e.g. JFK
        dest      which airport it flies to           e.g. SFO
        airline   who operates it (2-letter code)     e.g. DL
        month     1-12   (December has snow and holiday crowds)
        dow       day of week, 0 = Monday ... 6 = Sunday
        hour      scheduled departure hour, 0-23  (delays build up during the day)

    Label (what we want to predict):
        late      1 if the flight arrived 15+ minutes late, was cancelled,
                  or was diverted; otherwise 0.
                  15 minutes is the official US definition of "late".

WHY IS THIS FILE SHARED?
Training (ml/train.py) and the app (core/sources/history.py) must translate
flights in EXACTLY the same way. If training called JFK "17" and the app
called it "18", the model would quietly answer about the wrong airport.
Keeping the translation in one file makes that mistake impossible.
"""
from __future__ import annotations

import math

# The order of the columns the model sees. Never reorder this list without
# retraining: the model remembers columns by position, not by name.
FEATURES = ["origin", "dest", "airline", "month", "dow", "hour"]

# Which of those are "categories" (names) rather than quantities. For a
# category, bigger numbers don't mean "more": airport 17 isn't "more" than
# airport 3. Telling the model this lets it treat each airport separately.
CATEGORICAL = ["origin", "dest", "airline"]


def build_vocab(values) -> list[str]:
    """
    The list of every distinct name we saw, sorted. A name's position in
    this list becomes its number: if vocab is ["ATL", "BOS", ...], then
    ATL = 0 and BOS = 1. Sorting makes the numbering repeatable.
    """
    return sorted({str(v) for v in values})


def encode_row(origin: str, dest: str, airline: str, month: int, dow: int, hour: int,
               vocab: dict[str, list[str]]) -> list[float]:
    """
    Translate ONE flight into the model's row of numbers.

    A name the model never saw in training (say, a brand-new airline) is
    sent as "missing" (NaN = "not a number"). The model was built to cope
    with missing values, so it falls back to what it learned from the
    other features instead of crashing.
    """
    def code(kind: str, name: str) -> float:
        names = vocab[kind]
        return float(names.index(name)) if name in names else math.nan

    return [code("origin", origin), code("dest", dest), code("airline", airline),
            float(month), float(dow), float(hour)]


def categorical_mask() -> list[bool]:
    """True for each feature column that is a category (see CATEGORICAL above)."""
    return [f in CATEGORICAL for f in FEATURES]
