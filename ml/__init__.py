"""
ml/ - STRETCH GOAL: learn "how often is this route late?" from past flights.

Everything in this folder is OPTIONAL and separate from the core app (core/).
The core answers "is something going wrong now, or in the forecast?". This
folder adds a different kind of evidence: what usually happens on a
route, in a given month and weekday, judged from real US flight records.

Start with PROJECT.md: the goal, the rules we agreed before looking at any
data, and which files each way of running the project needs.

Files so far:
    PROJECT.md    - project card, decision contract, run modes, open items
    fetch_bts.py  - downloads the flight records into ml/data/ (not committed)
    build_notebook.py - writes and runs the notebook, delay_model.ipynb
    notebook_text.py  - the notebook's written observations (added after each real run)
    smoke_data.py - fake data, only for checking that the notebook runs
    outputs/      - results of each run (written by GitHub Actions)
    model/        - the final model, in the form the app loads

The app reads the model through core/sources/history.py.
"""
