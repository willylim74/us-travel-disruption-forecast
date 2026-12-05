"""
summarize.py - the ONLY place AI is used in the product.

The score, level, confidence and actions are already decided by the rules
in scoring.py before we get here. This file just turns that result into a
short paragraph a busy person can read in ten seconds.

Two ways to write it:
1. TEMPLATE (always available, free, instant): fill-in-the-blanks wording.
2. AI (optional): if an Anthropic API key is set (ANTHROPIC_API_KEY), we
   send the finished assessment to a Claude model and ask for a plain-English
   briefing. We tell it the level is final and to use only the evidence given.

If there is no key, the AI library isn't installed, or the call fails for
any reason, we quietly fall back to the template. The tool never breaks
because of the AI.
"""
from __future__ import annotations

import json
import os

from .models import Assessment

DEFAULT_MODEL = "claude-opus-5-5"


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
        "recommended_actions": a.actions,
    }, indent=1)


SYSTEM_PROMPT = (
    "You write short travel-risk briefings for a corporate operations team. "
    "You receive a risk assessment that has ALREADY been scored by deterministic rules. "
    "Do not change, question or re-derive the risk level, score or confidence. "
    "Use only the evidence provided; never add weather or events that are not in it. "
    "Write 2-4 plain sentences: the risk and its main cause, then the most important action. "
    "If sources were unavailable or confidence is low, say so briefly. No headings, no bullet points."
)


def summarize(a: Assessment, use_llm: bool = True) -> tuple[str, str]:
    """Return (summary text, who wrote it)."""
    fallback = template_summary(a)
    if not use_llm or not os.getenv("ANTHROPIC_API_KEY"):
        return fallback, "template"
    try:
        import anthropic   # imported here so the app runs fine without the library installed

        model = os.getenv("SUMMARY_MODEL", DEFAULT_MODEL)
        client = anthropic.Anthropic(timeout=30.0, max_retries=1)
        resp = client.messages.create(
            model=model,
            max_tokens=1024,
            output_config={"effort": "low"},   # a short summary doesn't need deep reasoning
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": _evidence_for_llm(a)}],
        )
        if resp.stop_reason == "refusal":
            return fallback, "template"
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        return (text, model) if text else (fallback, "template")
    except Exception:   # any problem at all (network, key, quota): use the template
        return fallback, "template"
