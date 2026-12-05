"""
notebook_text.py - the written observations that go into the notebook.

They are kept apart from the code on purpose: an observation may only be
written AFTER its result has been seen in a real run. Until then the entry
is missing and the notebook shows "Observation pending".

OBS keys match the obs("...") calls in build_notebook.py.
"""

SUMMARY = ""     # the one-page summary at the top, written last
SYNTHESIS = ""   # section "What we learned"
OBS: dict[str, str] = {}
