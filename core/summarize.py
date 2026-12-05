"""
summarize.py - the ONLY place AI is used in the product.

The score, level, confidence and actions are already decided by the rules
in scoring.py before we get here. This file just turns that result into a
short paragraph a busy person can read in ten seconds.

Two ways to write it:
1. TEMPLATE (always available, free, instant): fill-in-the-blanks wording.
2. AI (optional): if a Google Gemini API key is set (GEMINI_API_KEY), we
   send the finished assessment to a Gemini model and ask for a plain-English
   briefing. We tell it the level is final and to use only the evidence given.
   Gemini has a free tier: a key from Google AI Studio costs nothing, it just
   has a daily request limit, which a few test trips won't come close to.

If there is no key, the AI library isn't installed, or the call fails for
any reason, we quietly fall back to the template. The tool never breaks
because of the AI.
"""
from __future__ import annotations

import json
import os

from .models import Assessment

# Which Gemini models to try, in order. All are fast "Flash" models that
# Google's pricing page lists as free. Google renames and retires models now
# and then, so instead of betting on one name we keep a short list: if Google
# answers "model not found" (error 404) for one, we move on to the next.
# (We tried the nickname "gemini-flash-latest" first, but Google's stable API,
# which the library uses, answers 404 for it.)
# To choose a model yourself, set SUMMARY_MODEL, e.g. SUMMARY_MODEL=gemini-3.5-flash;
# it is then tried first.
FALLBACK_MODELS = ["gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-2.5-flash"]
DEFAULT_MODEL = FALLBACK_MODELS[0]


def template_summary(a: Assessment) -> str:
    route = f"{a.origin.iata} -> {a.destination.iata} on {a.travel_date:%a %b %d}"
    scored = [s for s in a.signals if s.points > 0]
    if not scored:
        evidence = "No disruption signals were found in the sources checked."
    else:
        top = scored[0]
        evidence = f"Main driver: {top.title} at {top.airport} ({top.source})."
        if len(scored) > 1:
            evidence += f" {len(scored) - 1} other signal(s) noted."
    if a.level == "Unknown":   # we couldn't look, so we must not sound reassuring
        return f"{route}: risk unknown. {a.actions[0]}"
    return (f"{route}: {a.level} disruption risk (score {a.score}/100, confidence {a.confidence.lower()}). "
            f"{evidence} Recommended: {a.actions[0]}")


def _evidence_for_llm(a: Assessment) -> str:
    """Pack the finished result into compact JSON for the model to read."""
    return json.dumps({
        "route": f"{a.origin.city} ({a.origin.iata}) to {a.destination.city} ({a.destination.iata})",
        "travel_date": a.travel_date.isoformat(), "days_out": a.days_out,
        "risk_level": a.level, "score": a.score, "confidence": a.confidence,
        "confidence_reasons": a.confidence_reasons,
        "signals": [{"source": s.source, "airport": s.airport, "title": s.title,
                     "detail": s.detail, "points": s.points} for s in a.signals if s.points > 0][:12],
        "unavailable_sources": [f"{r.source} ({r.airport})" for r in a.sources if not r.ok],
        "weather_not_checked_at": a.unchecked_airports,
        "recommended_actions": a.actions,
    }, indent=1)


SYSTEM_PROMPT = (
    "You write short travel-risk briefings for a corporate operations team. "
    "You receive a risk assessment that has ALREADY been scored by deterministic rules. "
    "Do not change, question or re-derive the risk level, score or confidence. "
    "Use only the evidence provided; never add weather or events that are not in it. "
    "Write 2-4 plain sentences: the risk and its main cause, then the most important action. "
    "If sources were unavailable or confidence is low, say so briefly. "
    "If the risk level is Unknown, say plainly that the weather could not be checked and the trip "
    "must not be treated as safe. No headings, no bullet points."
)


def summarize(a: Assessment, use_llm: bool = True) -> tuple[str, str, str]:
    """Return (summary text, who wrote it, why the AI wasn't used).

    The third value is empty when Gemini wrote the summary, or when nobody
    asked for AI. Otherwise it is a short, plain reason ("the Gemini library
    isn't installed", "Gemini error: ...") that the page shows in small print,
    so a silent fall-back to the template can be diagnosed.
    """
    fallback = template_summary(a)
    if not use_llm:
        return fallback, "template", ""
    # .strip() removes stray spaces or line breaks that sneak in when a key is pasted.
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        return fallback, "template", "No GEMINI_API_KEY was found."
    try:
        # Imported here, not at the top, so the app still runs for people who
        # never installed the Gemini library.
        from google import genai
        from google.genai import types
    except ImportError:
        return fallback, "template", ("The Gemini library isn't installed. In the project folder run "
                                      "`pip install -r requirements.txt` (or `uv sync`), then restart the app.")
    # The models to try: the one you chose (if any) first, then our list,
    # skipping repeats.
    chosen = (os.getenv("SUMMARY_MODEL") or "").strip()
    models = list(dict.fromkeys([m for m in [chosen, *FALLBACK_MODELS] if m]))
    # timeout is in milliseconds: give up after 30 seconds rather than
    # leave the page spinning.
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=30_000))
    not_found = []
    for model in models:
        try:
            resp = client.models.generate_content(
                model=model,
                contents=_evidence_for_llm(a),          # the finished assessment, as JSON
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,   # the house rules for the writer
                    temperature=0.3,                    # low = plain, consistent wording
                ),
            )
        except Exception as e:
            # 404 = Google doesn't know this model name (renamed or retired):
            # try the next one on the list.
            if getattr(e, "code", None) == 404:
                not_found.append(model)
                continue
            # Any other problem (network, bad key, free-tier limit hit) would
            # be the same for every model, so stop and use the template.
            # Keep the error's own words (they say what went wrong) but cut them short.
            detail = " ".join(str(e).split())[:300]
            return fallback, "template", f"Gemini error ({model}): {type(e).__name__}: {detail}"
        # resp.text is empty (None) if Gemini blocked the reply or wrote nothing.
        text = (resp.text or "").strip()
        if not text:
            return fallback, "template", f"Gemini ({model}) sent back no text, so the template was used."
        return text, model, ""
    return fallback, "template", ("Google didn't recognise any of these model names: " + ", ".join(not_found)
                                  + ". Set SUMMARY_MODEL to a current one (see README).")
