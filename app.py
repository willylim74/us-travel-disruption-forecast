"""
app.py - the web page. Run it with:   streamlit run app.py

Streamlit is a Python library that turns a plain script into a web page:
each st.something(...) call below draws one thing on the screen, top to
bottom. When the user clicks a button, Streamlit simply re-runs this file.

This file contains NO risk logic on purpose. It collects the inputs, calls
core.assess_trip(...), and displays the Assessment it gets back.
"""
from __future__ import annotations

import os
from contextlib import nullcontext
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import streamlit as st

from core import assess_trip
from core.airports import AIRPORTS
from core.demo import DEMO_TODAY, demo_mode
from core.http import clear_cache
from core.sources import history
from core.sources.openmeteo import FORECAST_HORIZON_DAYS
from core.summarize import summarize

st.set_page_config(page_title="Travel Disruption Check", page_icon="✈️", layout="centered")

# Colours for each risk level, so the headline can be read at a glance.
LEVEL_STYLE = {"Low": ("🟢", "green"), "Moderate": ("🟡", "orange"),
               "High": ("🟠", "red"), "Severe": ("🔴", "red"),
               "Unknown": ("⚪", "gray")}   # the weather couldn't be checked: never shown as green

# Streamlit shows the big numbers ("metrics") on one line and cuts off
# anything too long with "...". On a narrow screen that hid words like
# "Unknown" and "Moderate". This small style rule makes them a bit smaller
# and lets them wrap onto a second line instead of being cut off.
st.markdown("""<style>
[data-testid="stMetricValue"] { font-size: 1.9rem; }
[data-testid="stMetricValue"] * { white-space: normal !important; overflow: visible !important;
                                   text-overflow: clip !important; }
</style>""", unsafe_allow_html=True)

st.title("✈️ US travel disruption check")
st.caption("Pick a US route and date. The tool checks live airport status and weather from "
           "public sources, scores the risk with transparent rules, and suggests what to do.")

# ------------------------------------------------------------------ SIDEBAR
with st.sidebar:
    st.header("Options")
    demo = st.toggle("Demo mode (sample winter-storm data)", value=False,
                     help="Uses saved sample replies instead of the live APIs. "
                          "'Today' becomes Sat Dec 5 2026, with a storm heading for New York.")
    # The Gemini key can come from an environment variable, or from Streamlit's
    # secrets file (.streamlit/secrets.toml, which git ignores so the key is
    # never committed). If it's only in the secrets file, copy it into the
    # environment so core/summarize.py finds it the same way either way.
    # SUMMARY_MODEL (which Gemini model to use) and SUMMARY_TIMEOUT_S (how many
    # seconds to wait for it) can be set the same two ways.
    for name in ("GEMINI_API_KEY", "SUMMARY_MODEL", "SUMMARY_TIMEOUT_S"):
        if not os.getenv(name):
            try:
                if name in st.secrets:
                    os.environ[name] = str(st.secrets[name])
            except Exception:   # no secrets file at all: that's fine, just no key
                pass
    llm_available = bool(os.getenv("GEMINI_API_KEY"))
    use_llm = st.toggle("AI-written summary (Gemini)", value=llm_available, disabled=not llm_available,
                        help="Needs a free GEMINI_API_KEY. The AI only words the summary; it never sets the score.")
    if not llm_available:
        st.caption("No GEMINI_API_KEY set: summaries use a fixed template.")
    # Stretch goal: a model trained on two years of past flights (ml/delay_model.ipynb).
    have_model = (history.MODEL_DIR / "delay_model_trees.joblib").exists()
    use_history = st.toggle("Typical pattern from past flights (ML)", value=have_model, disabled=not have_model,
                            help="How often this route is usually late in this month and on this weekday, "
                                 "from a model trained on US flight records. It only adds points for dates "
                                 "beyond the weather forecasts; closer in it is shown as background.")
    if not have_model:
        st.caption("No trained model in ml/model/, so this is off.")
    if st.button("Clear cached data"):
        clear_cache()
        st.success("Cache cleared.")

# ------------------------------------------------------------------- INPUTS
# Dropdowns instead of typing boxes, so users pick from a list.
#
# The airport list: one entry per airport we know, sorted by city name, e.g.
# "New York (JFK) · John F. Kennedy Intl". A dictionary maps each of those
# labels back to its airport code, because the code is what the core wants.
AIRPORT_LABELS = {f"{ap.city} ({ap.iata}) · {ap.name}": ap.iata
                  for ap in sorted(AIRPORTS.values(), key=lambda a: (a.city, a.iata))}
LABELS = list(AIRPORT_LABELS)


def _label_for(code: str) -> int:
    """Position of an airport in the list, used to pre-select a default."""
    return next(i for i, lbl in enumerate(LABELS) if AIRPORT_LABELS[lbl] == code)


# The date range offered by the calendar. "Today" is the earliest date that
# is still today anywhere in the US (Honolulu is the last to change day),
# so no traveller sees their own today greyed out. The last date offered is
# 30 days ahead, so people can check trips they are planning. Note that
# weather forecasts only reach about 15 days; for dates beyond that the
# results page says plainly that there is no forecast yet. Demo mode
# pretends today is Sat Dec 5 2026, so the calendar follows that.
MAX_DAYS_AHEAD = 30
today = DEMO_TODAY if demo else datetime.now(ZoneInfo("Pacific/Honolulu")).date()
last_day = today + timedelta(days=MAX_DAYS_AHEAD)

# st.form groups the inputs so the check only runs when "Assess" is pressed.
with st.form("trip"):
    c1, c2 = st.columns(2)
    # st.selectbox = a dropdown. The user can also type a few letters into
    # it to jump to a match ("chi" finds Chicago). accept_new_options=True
    # also lets them type a place that is NOT in the list (e.g. "Boise");
    # the core then finds the nearest airport and says so on the results.
    origin = c1.selectbox("From", LABELS, index=_label_for("JFK"), accept_new_options=True,
                          help="Pick an airport, or type a few letters to search. "
                               "Not listed? Type any US city and press Enter.")
    destination = c2.selectbox("To", LABELS, index=_label_for("SFO"), accept_new_options=True,
                               help="Pick an airport, or type any US city and press Enter.")
    # st.date_input = a pop-up calendar. min_value/max_value grey out dates
    # we can't assess (the past, and beyond the forecast range).
    when = st.date_input("Travel date", value=today + timedelta(days=1),
                         min_value=today, max_value=last_day, format="MM/DD/YYYY",
                         help=f"Pick a date from today up to {MAX_DAYS_AHEAD} days ahead. Weather "
                              f"forecasts only reach about {FORECAST_HORIZON_DAYS} days, so later "
                              "dates get a 'check again closer to the date' answer.")
    submitted = st.form_submit_button("Assess", type="primary", width="stretch")

# A picked label becomes its airport code ("SFO"); typed-in text is passed
# through unchanged, for the core to look up.
origin = AIRPORT_LABELS.get(origin, origin)
destination = AIRPORT_LABELS.get(destination, destination)

if not submitted:
    st.info("Tip: switch on **Demo mode** in the sidebar (top-left arrow on mobile) to see a stormy example.")
    st.stop()   # nothing more to draw until the user presses Assess

# ---------------------------------------------------------------------- RUN
try:
    with st.spinner("Checking FAA, National Weather Service and Open-Meteo..."):
        # In demo mode, swap the internet for saved sample data.
        with demo_mode() if demo else nullcontext():
            a = assess_trip(origin, destination, when,
                            today=DEMO_TODAY if demo else None,
                            use_llm=False,   # the AI summary comes later, see the end of this file
                            use_history=use_history)
except ValueError as exc:        # bad input, e.g. an unknown city or a past date
    st.error(str(exc))
    st.stop()

# ----------------------------------------------------------------- HEADLINE
icon, colour = LEVEL_STYLE[a.level]
when_txt = "today" if a.days_out == 0 else "tomorrow" if a.days_out == 1 else f"in {a.days_out} days"
st.subheader(f"{a.origin.iata} → {a.destination.iata} · {a.travel_date:%a %b %d} ({when_txt})")
if demo:
    st.warning("Demo mode: sample data, not live conditions.")

# Is the trip further away than any weather forecast reaches? Then "no
# signals found" does NOT mean "low risk": it means "nobody knows yet".
# We say that plainly instead of showing a reassuring green "Low".
beyond_forecast = a.days_out > FORECAST_HORIZON_DAYS
recheck_from = a.travel_date - timedelta(days=FORECAST_HORIZON_DAYS)
# ...unless the history model has a typical pattern for this route: then
# that pattern IS the answer for now, clearly labelled as such.
pattern = next((s for s in a.signals if s.category == "historical"), None)
typical_only = beyond_forecast and pattern is not None

m1, m2, m3 = st.columns(3)
if typical_only:
    m1.metric("Risk (typical pattern)", f"{icon} {a.level}")
    m2.metric("Score", f"{a.score}/100")
    st.info(f"**No weather forecast covers {a.travel_date:%a %b %d} yet**, so this is the *typical pattern* "
            f"for this route from past flights: {pattern.title.replace(' (typical pattern)', '').replace('Usually', 'usually', 1)}. "
            f"It can't see this year's weather and can be several points too low in a bad season. "
            f"Check again from **{recheck_from:%a %b %d}**, when forecasts take over.")
elif beyond_forecast:
    # Kept short: the big metric text is cut off with "..." when it doesn't
    # fit its column, so the explanation goes in the small label instead.
    m1.metric("Risk (no forecast yet)", "⚪ Unknown")
    m2.metric("Score", "–")
    st.warning(f"**No weather forecast covers {a.travel_date:%a %b %d} yet.** Forecasts reach about "
               f"{FORECAST_HORIZON_DAYS} days ahead, so there is nothing to assess this far out. "
               f"This is not a 'low risk' result. Check again from **{recheck_from:%a %b %d}**.")
elif a.level == "Unknown":
    # Every weather source failed for at least one airport. We found nothing
    # because we couldn't look, so we say that, in red, instead of "Low".
    m1.metric("Risk (can't assess)", "⚪ Unknown")
    m2.metric("Score", "–")
    st.error(f"**Live weather for {' and '.join(a.unchecked_airports)} could not be checked.** "
             "This is not an all-clear. See *Sources checked* below for what failed, then try again "
             "or check weather.gov and the airline yourself.")
else:
    m1.metric("Risk", f"{icon} {a.level}")
    m2.metric("Score", f"{a.score}/100")
    if a.unchecked_airports:   # evidence found, but one end of the trip is a blind spot
        st.warning(f"Live weather for {' and '.join(a.unchecked_airports)} could not be checked, "
                   "so the real risk may be higher than shown.")
m3.metric("Confidence", a.confidence)



def show_summary(text: str, by: str, note: str = "", waiting: bool = False) -> None:
    st.markdown(f"**Summary** · _{'AI: ' + by if by != 'template' else 'template'}_")
    st.write(text)
    if waiting:
        st.caption("Writing the AI summary... The result above and below is already complete.")
    elif note:   # AI was switched on but couldn't be used: say why, in small print
        st.caption(f"AI summary not used: {note}")


# SPEED: the AI can take several seconds to answer, but the risk, score,
# actions and evidence don't depend on it. So we draw the whole page now
# with the instant template summary, and keep an empty "slot" (st.empty)
# here. At the very end of this file we ask Gemini and, when it answers,
# swap its summary into this slot. The reader never waits for the AI.
summary_slot = st.empty()
want_ai = use_llm and not beyond_forecast
if not beyond_forecast:   # the normal summary would wrongly read as "all clear"
    with summary_slot.container():
        show_summary(a.summary, a.summary_by, waiting=want_ai)

# ------------------------------------------------------------------ ACTIONS
st.markdown("### What to do")
# Far out, the generic "re-run 2-3 days before travel" line repeats the re-check advice below.
scoring_noise = {"This is a long-range outlook: re-run the check 2-3 days before travel before changing bookings."}
if beyond_forecast:
    if typical_only:
        for act in a.actions:
            if act not in scoring_noise:
                st.markdown(f"- {act}")
    else:
        st.markdown("- Nothing to act on yet.")
    st.markdown(f"- Check this route again from {recheck_from:%a %b %d}, when the first forecasts for your date appear.")
else:
    for act in a.actions:
        st.markdown(f"- {act}")

# ----------------------------------------------------------------- EVIDENCE
st.markdown("### Evidence")
for ep, ap in zip(a.endpoint_scores, (a.origin, a.destination)):
    role = "Origin" if ap is a.origin else "Destination"
    st.markdown(f"**{role}: {ap.iata}** ({ap.name}) · endpoint score {ep.score}"
                + (f" · {ep.corroborating} other evidence type(s) agree" if ep.corroborating else ""))
    mine = [s for s in a.signals if s.airport == ap.iata]
    if not mine:
        st.caption("No disruption signals found.")
    for s in mine:
        label = f"+{s.points} pts · {s.title} · {s.source}" if s.points else f"info · {s.title} · {s.source}"
        with st.expander(label):
            st.write(s.detail)
            if s.observed_at:
                st.caption(f"Issued/updated: {s.observed_at:%Y-%m-%d %H:%M %Z}")
            st.markdown(f"[Verify at source]({s.link})")

with st.expander("How the score was calculated"):
    st.markdown(
        "- Each piece of evidence gets points from a fixed rule table (see `core/scoring.py` and `core/sources/`).\n"
        "- Each airport's score = its **worst** signal, +5 for each other *type* of evidence that agrees (max +15).\n"
        "- Trip score = worse airport + 25% of the other airport, capped at 100.\n"
        "- Levels: Low < 15 ≤ Moderate < 35 ≤ High < 60 ≤ Severe.\n"
        "- Confidence depends on how far out the trip is and whether every source answered.\n"
        "- The typical pattern from past flights only scores beyond the ~15-day forecasts: 0 points at "
        "the usual late rate, +12 per 10 points above it, at most 30. It never counts as \"agreeing\".")
    for r in a.confidence_reasons:
        st.markdown(f"- {r}")

# ------------------------------------------------------------ SOURCE STATUS
st.markdown("### Sources checked")
rows = []
for r in a.sources:
    status = "❌ unavailable" if not r.ok else ("⏭️ not applicable" if r.skipped_reason and not r.signals else "✅ ok")
    rows.append({"Source": r.source, "Airport": r.airport, "Status": status,
                 "Signals": len(r.signals), "Note": r.error or r.skipped_reason or ""})
st.dataframe(rows, hide_index=True, width="stretch")

if a.resolution_notes:
    st.markdown("### Assumptions")
    for n in a.resolution_notes:
        st.markdown(f"- {n}")
st.caption(f"Generated {a.generated_at:%Y-%m-%d %H:%M UTC}. Decision support only: always confirm with the airline.")

# ------------------------------------------------------------- AI SUMMARY
# Everything above is already on screen. Now (optionally) ask Gemini for the
# summary and swap it into the slot we kept near the top.
if want_ai:
    text, by, note = summarize(a, use_llm=True)
    with summary_slot.container():
        show_summary(text, by, note)
