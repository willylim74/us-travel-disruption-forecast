"""
http.py - how the program talks to outside websites.

Every source goes through these few functions instead of calling the
internet directly. Doing it in one place gives us three things for free:

1. A polite "User-Agent": a name tag sent with every request. The US
   National Weather Service asks every caller to identify itself, and may
   block anonymous traffic.
2. A timeout: if a website takes longer than 10 seconds, we give up on it
   instead of making the user wait forever. The rest of the report still
   works; that source is simply shown as "unavailable".
3. A short-lived memory (a "cache"): if two people ask about Chicago within
   five minutes, we reuse the first answer instead of asking again. This
   keeps the tool fast and avoids hammering free public services.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Any, Optional

import requests  # a popular, well-tested library for making web requests

# os.getenv("NAME", default) reads a setting from the environment, so these
# can be changed without editing code. The second value is the default.
USER_AGENT = os.getenv(
    "NWS_USER_AGENT",
    "us-travel-disruption-forecast/0.1 (prototype; https://github.com/willylim74/us-travel-disruption-forecast)",
)
TIMEOUT_S = float(os.getenv("HTTP_TIMEOUT_S", "10"))      # give up after this many seconds
CACHE_TTL_S = int(os.getenv("HTTP_CACHE_TTL_S", "300"))   # remember answers for 5 minutes

# A Session reuses the same network connection for many requests (faster),
# and lets us attach the name tag once instead of on every call.
_session = requests.Session()
_session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/geo+json, application/json, */*"})

# The cache is a dictionary: question -> (time we got the answer, the answer).
_cache: dict[tuple, tuple[float, Any]] = {}
# We ask several sources at the same time (see assess.py). A Lock makes sure
# two of them never edit the cache at the exact same moment and corrupt it.
_lock = threading.Lock()


# Demo mode (see demo.py): when set, this function answers instead of the
# internet, using saved sample replies. Useful offline or in an interview
# when the real weather happens to be calm.
_offline_responder = None


def set_offline_responder(fn) -> None:
    global _offline_responder
    _offline_responder = fn


class SourceError(RuntimeError):
    """Raised when a website fails. Each source catches it and reports 'unavailable'."""


def _get(url: str, params: Optional[dict], parse: str):
    if _offline_responder is not None:
        return _offline_responder(url, params or {}, parse)

    # Build a "key" that uniquely describes this question, for the cache.
    key = (url, tuple(sorted((params or {}).items())), parse)
    now = time.time()

    # Step 1: have we asked this exact question in the last few minutes?
    with _lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < CACHE_TTL_S:
            return hit[1]

    # Step 2: no, so ask the website.
    try:
        resp = _session.get(url, params=params, timeout=TIMEOUT_S)
    except requests.RequestException as exc:
        # Network trouble (no connection, timeout...). Turn it into our own,
        # simpler error type with a short, readable message.
        raise SourceError(f"network error: {exc.__class__.__name__}") from exc
    if resp.status_code != 200:   # 200 means "OK" in web language
        raise SourceError(f"HTTP {resp.status_code} from {url.split('/')[2]}")

    # Step 3: read the reply (JSON is structured data; text is used for XML).
    value = resp.json() if parse == "json" else resp.text

    # Step 4: remember it for next time.
    with _lock:
        _cache[key] = (now, value)
    return value


def get_json(url: str, params: Optional[dict] = None) -> Any:
    """Fetch a URL that answers in JSON and return it as Python dicts/lists."""
    return _get(url, params, "json")


def get_text(url: str, params: Optional[dict] = None) -> str:
    """Fetch a URL and return the raw text (used for the FAA's XML feed)."""
    return _get(url, params, "text")


def clear_cache() -> None:
    """Forget everything (the screen's 'refresh' button uses this)."""
    with _lock:
        _cache.clear()
