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

import streamlit as st

from core import assess_trip
from core.demo import DEMO_TODAY, demo_mode
from core.http import clear_cache
from core.sources import history

st.set_page_config(page_title="Travel Disruption Check", page_icon="✈️", layout="centered")

# Colours for each risk level, so the headline can be read at a glance.
LEVEL_STYLE = {"Low": ("🟢", "green"), "Moderate": ("🟡", "orange"),
               "High": ("🟠", "red"), "Severe": ("🔴", "red")}

st.title("✈️ US travel disruption check")
st.caption("Enter a US route and date. The tool checks live airport status and weather from "
           "public sources, scores the risk with transparent rules, and suggests what to do.")

# ------------------------------------------------------------------ SIDEBAR
with st.sidebar:
    st.header("Options")
    demo = st.toggle("Demo mode (sample winter-storm data)", value=False,
                     help="Uses saved sample replies instead of the live APIs. "
                          "'Today' becomes Sat Dec 5 2026, with a storm heading for New York.")
    llm_available = bool(os.getenv("ANTHROPIC_API_KEY"))
    use_llm = st.toggle("AI-written summary", value=llm_available, disabled=not llm_available,
                        help="Needs ANTHROPIC_API_KEY. The AI only words the summary; it never sets the score.")
    if not llm_available:
        st.caption("No ANTHROPIC_API_KEY set: summaries use a fixed template.")
    # Stretch goal: the ML model trained on past flights (see ml/ and README).
    have_model = (history.MODEL_DIR / "delay_model.joblib").exists()
    use_history = st.toggle("Historical delay model (ML, stretch goal)", value=have_model, disabled=not have_model,
                            help="Adds 'how often is this route late in this month, on this weekday?' from a "
                                 "model trained on US BTS flight records. Works for any date, even beyond the forecasts.")
    if not have_model:
        st.caption("No trained model in ml/model/: run `python -m ml.fetch_bts` then `python -m ml.train`.")
    if st.button("Clear cached data"):
        clear_cache()
        st.success("Cache cleared.")

# ------------------------------------------------------------------- INPUTS
# st.form groups the inputs so the check only runs when "Assess" is pressed.
with st.form("trip"):
    c1, c2 = st.columns(2)
    origin = c1.text_input("From", "New York", help="City or airport code, e.g. NYC, ORD, Boise")
    destination = c2.text_input("To", "San Francisco")
    when = st.text_input("Travel date", "tomorrow", help="e.g. today, tomorrow, Friday, 2026-12-07, 12/7")
    submitted = st.form_submit_button("Assess", type="primary", width="stretch")

if not submitted:
    st.info("Tip: switch on **Demo mode** in the sidebar (top-left arrow on mobile) to see a stormy example.")
    st.stop()   # nothing more to draw until the user presses Assess

# ---------------------------------------------------------------------- RUN
try:
    with st.spinner("Checking FAA, National Weather Service and Open-Meteo..."):
        # In demo mode, swap the internet for saved sample data.
        with demo_mode() if demo else nullcontext():
            a = assess_trip(origin, destination, when,
                            today=DEMO_TODAY if demo else None, use_llm=use_llm,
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

m1, m2, m3 = st.columns(3)
m1.metric("Risk", f"{icon} {a.level}")
m2.metric("Score", f"{a.score}/100")
m3.metric("Confidence", a.confidence)

st.markdown(f"**Summary** · _{'AI: ' + a.summary_by if a.summary_by != 'template' else 'template'}_")
st.write(a.summary)

# ------------------------------------------------------------------ ACTIONS
st.markdown("### What to do")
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
        "- The historical model (if on) adds 0-30 points: 0 at a normal ~20% late rate, +12 per 10 points above.")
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
