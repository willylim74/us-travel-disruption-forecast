"""
The "core" package: all the real logic lives here, with no user interface.

HOW TO READ THIS CODE (suggested order)
---------------------------------------
1. models.py    - the shapes of the data we pass around (start here).
2. http.py      - how we talk to the internet, politely and safely.
3. airports.py  - turning "New York" into a real airport with coordinates.
4. dates.py     - turning "tomorrow" into a real calendar date.
5. sources/     - one file per outside data provider (FAA, NWS, Open-Meteo,
                  plus the optional history model from ml/).
                  Each one turns that provider's raw reply into "Signals".
6. scoring.py   - plain, readable rules that turn Signals into a risk score.
7. assess.py    - the conductor: runs steps 3 to 6 in order.
8. summarize.py - optional: asks an AI model to write a short paragraph.
                  The AI never changes the score; it only describes it.

WHY KEEP THE CORE SEPARATE FROM THE SCREEN?
The web page (app.py, built with Streamlit) only *displays* what the core
returns. That means we could later put a different front door on the same
logic (for example a FastAPI web service, a Slack bot or a nightly email)
without rewriting any of the thinking.
"""
from .assess import assess_trip
from .models import Assessment, Signal, SourceResult

# __all__ lists what other code is meant to import from this package.
__all__ = ["assess_trip", "Assessment", "Signal", "SourceResult"]
