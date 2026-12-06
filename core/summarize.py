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
import time

from .models import Assessment

# Which Gemini models to try, in order. All are fast "Flash" models that
# Google's pricing page lists as free. Google renames and retires models now
# and then, so instead of betting on one name we keep a short list: if Google
# answers "model not found" (error 404) for one, we move on to the next.
# (We tried the nickname "gemini-flash-latest" first, but Google's stable API,
# which the library uses, answers 404 for it.)
# To choose a model yourself, set SUMMARY_MODEL, e.g. SUMMARY_MODEL=gemini-3.5-flash;
# it is then tried first.
# SPEED: "Flash-Lite" goes first because it is the quickest, and a 3-sentence
# summary of facts we hand it doesn't need a bigger model.
FALLBACK_MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash", "gemini-2.5-flash"]
MAX_SUMMARY_TOKENS = 400   # a "token" is roughly 3/4 of a word: plenty for 2-4 sentences
CACHE_SECONDS = 30 * 60    # reuse a summary for the same result for 30 minutes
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
    # How long to wait for one model. The library also sends this number to
    # Google as the server's own deadline (the "X-Server-Timeout" header), so
    # a short value makes Google itself give up and answer "504
    # DEADLINE_EXCEEDED". That is what happened with our first 30-second
    # limit. The timeout setting is in milliseconds, hence the * 1000.
    per_try_s = _timeout_s()

    # SPEED: the same result (same route, date, evidence and level) asked
    # again within 30 minutes gets the summary we already have, instantly.
    # The key is the exact text we would send, so any change in the
    # evidence means a fresh summary.
    evidence = _evidence_for_llm(a)
    cache_key = (evidence, tuple(models))
    hit = _cache.get(cache_key)
    if hit and time.monotonic() - hit[0] < CACHE_SECONDS:
        return hit[1], hit[2], ""
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=int(per_try_s * 1000)))
    started = time.monotonic()
    not_found, problems = [], []   # models Google didn't know; other models that failed, and why
    for model in models:
        # Stop trying more models once two full waits have gone by, so the
        # page never spins for too long. The template is always the backup.
        if problems and time.monotonic() - started > 2 * per_try_s:
            break   # we've already waited long enough: use the template
        try:
            resp = _ask(client, types, model, evidence)
        except Exception as e:
            kind = _classify(e)
            if kind == "unknown_model":   # renamed or retired: try the next name
                not_found.append(model)
                continue
            if kind in ("busy", "limit"):  # this model is slow, overloaded or out of quota:
                problems.append((model, _friendly(kind, e)))   # another model may still work
                continue
            # Anything else (a bad key, no internet) would be the same for every
            # model, so stop now and say why in plain words.
            return fallback, "template", _friendly(kind, e)
        # resp.text is empty (None) if Gemini blocked the reply or wrote nothing.
        text = (resp.text or "").strip()
        if not text:
            return fallback, "template", f"Gemini ({model}) sent back no text, so the template was used."
        _cache[cache_key] = (time.monotonic(), text, model)   # remember it for next time
        return text, model, ""
    if problems:
        tried = "; ".join(f"{m}: {why}" for m, why in problems)
        return fallback, "template", f"Gemini didn't answer in time, so the template was used ({tried})."
    return fallback, "template", ("Google didn't recognise any of these model names: " + ", ".join(not_found)
                                  + ". Set SUMMARY_MODEL to a current one (see README).")


_cache: dict[tuple, tuple[float, str, str]] = {}   # (evidence, models) -> (when, text, model)


def _thinking(types, model: str):
    """SPEED: ask the model to skip most of its "thinking" step.

    Newer Gemini models think before answering, which is useful for hard
    problems and only slow for a short summary. Gemini 3 models take a
    thinking *level*; Gemini 2.5 models take a thinking *budget* in tokens,
    where 0 means "don't think". Other names get no setting at all.
    """
    if model.startswith("gemini-3"):
        return types.ThinkingConfig(thinking_level="MINIMAL")
    if model.startswith("gemini-2.5"):
        return types.ThinkingConfig(thinking_budget=0)
    return None


def _ask(client, types, model: str, evidence: str):
    """One request to one model: our house rules, the evidence, short and quick."""
    def config(thinking):
        return types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,     # the house rules for the writer
            temperature=0.3,                      # low = plain, consistent wording
            max_output_tokens=MAX_SUMMARY_TOKENS,  # keep it short (also faster)
            thinking_config=thinking,
        )
    thinking = _thinking(types, model)
    try:
        return client.models.generate_content(model=model, contents=evidence, config=config(thinking))
    except Exception as e:
        # Error 400 = "bad request". If a model doesn't accept our thinking
        # setting, ask once more without it rather than give up.
        if thinking is not None and getattr(e, "code", None) == 400:
            return client.models.generate_content(model=model, contents=evidence, config=config(None))
        raise


# ------------------------------------------------------------ ERROR SORTING
# Google answers a failed request with a number (an HTTP status code). We sort
# those numbers into a few kinds, because each kind needs a different reaction.
DEFAULT_TIMEOUT_S = 60   # per model; change it with SUMMARY_TIMEOUT_S (seconds)
BUSY_CODES = {500, 502, 503, 504}   # Google's side was overloaded or too slow
KEY_CODES = {400, 401, 403}          # usually a wrong or disabled API key


def _timeout_s() -> float:
    """Seconds to wait for one model: SUMMARY_TIMEOUT_S if set to a number, else 60."""
    try:
        value = float(os.getenv("SUMMARY_TIMEOUT_S") or DEFAULT_TIMEOUT_S)
    except ValueError:   # not a number, e.g. "sixty": ignore it
        value = DEFAULT_TIMEOUT_S
    return max(10.0, value)   # below 10 seconds Gemini rarely has time to answer


def _classify(e: Exception) -> str:
    code = getattr(e, "code", None)
    if code == 404:
        return "unknown_model"
    if code == 429:
        return "limit"   # free-tier limit; each model has its own, so the next may work
    if code in BUSY_CODES or "timeout" in type(e).__name__.lower():
        return "busy"
    if code in KEY_CODES:
        return "key"
    return "other"


def _friendly(kind: str, e: Exception) -> str:
    """A short, plain reason for the small print under the summary."""
    status = getattr(e, "status", None) or ""
    code = getattr(e, "code", None)
    tag = f" ({code} {status})" if code and status else f" ({code})" if code else ""
    if kind == "busy":
        return f"Google's server was busy or too slow{tag}"
    if kind == "limit":
        return f"free-tier request limit reached{tag}"
    if kind == "key":
        return f"Google rejected the API key{tag}. Check GEMINI_API_KEY."
    # Anything else: keep the error's own words, cut short.
    detail = " ".join(str(e).split())[:200]
    return f"Gemini error: {type(e).__name__}: {detail}"
