"""
ml/ - STRETCH GOAL: learn "how often is this route late?" from history.

Everything in this folder is OPTIONAL and separate from the core app. The
core (core/) answers "is something going wrong right now, or in the
forecast?". This folder adds a different kind of evidence: what usually
happens on this route, in this month, on this weekday, judged from about
two years of real US flight records.

Why bother? The weather forecasts stop after about 16 days. For a trip
three weeks out, the core app has nothing to say. History still does:
"about 1 in 4 JFK -> SFO flights in December arrive late".

HOW TO READ THIS FOLDER (suggested order)
-----------------------------------------
1. fetch_bts.py - download the official flight records from the US Bureau
                  of Transportation Statistics (BTS) and keep only the few
                  columns and airports we need.
2. features.py  - turn one flight record into the numbers a model can read
                  (shared by training AND by the app, so they always agree).
3. train.py     - teach the model, test it honestly on months it has never
                  seen, compare it with a simple "average rate" rule, and
                  save the result into ml/model/.

The app reads ml/model/ through core/sources/history.py, which turns the
model's answer into an ordinary Signal. The scoring rules don't change.
"""
