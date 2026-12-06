"""
Tests for the optional AI-written summary (core/summarize.py).

These never call Google: we swap in a pretend Gemini client that records
what it was asked and hands back a canned reply. That lets us check our side
of the conversation (key handling, model choice, falling back to the
template) without a key and without the internet.
"""
from types import SimpleNamespace

import pytest
from google import genai

from core import assess_trip
from core import summarize as summ
from core.demo import DEMO_TODAY, demo_mode


@pytest.fixture
def assessment():
    with demo_mode():
        return assess_trip("JFK", "SFO", "tomorrow", today=DEMO_TODAY, use_llm=False)


CANNED = "Storm in New York: expect delays. Rebook early."


class FakeClient:
    """Stands in for genai.Client. Set `reply` (text) or `error` before use."""
    reply, error, calls = CANNED, None, []

    def __init__(self, api_key=None, http_options=None):
        FakeClient.calls.append({"api_key": api_key})
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, model, contents, config):
        FakeClient.calls.append({"model": model, "contents": contents,
                                 "system": config.system_instruction,
                                 "thinking": config.thinking_config,
                                 "max_tokens": config.max_output_tokens})
        if FakeClient.error:
            raise FakeClient.error
        return SimpleNamespace(text=FakeClient.reply)


@pytest.fixture(autouse=True)
def fake_gemini(monkeypatch):
    FakeClient.reply, FakeClient.error, FakeClient.calls = CANNED, None, []
    summ._cache.clear()   # each test starts with no remembered summaries
    monkeypatch.setattr(genai, "Client", FakeClient)
    monkeypatch.delenv("SUMMARY_MODEL", raising=False)


def test_no_key_uses_template(monkeypatch, assessment):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    text, by, note = summ.summarize(assessment)
    assert by == "template" and FakeClient.calls == [] and "GEMINI_API_KEY" in note


def test_key_uses_gemini_with_finished_result(monkeypatch, assessment):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_API_KEY", " test-key\n")   # pasted with stray whitespace
    assert summ.summarize(assessment) == (FakeClient.reply, summ.DEFAULT_MODEL, "")
    call = FakeClient.calls[-1]
    assert FakeClient.calls[0]["api_key"] == "test-key"
    assert assessment.level in call["contents"]          # the model is told the final level
    assert "ALREADY been scored" in call["system"]


def test_model_can_be_chosen(monkeypatch, assessment):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("SUMMARY_MODEL", "gemini-3.5-flash")
    assert summ.summarize(assessment)[1] == "gemini-3.5-flash"


class NotFound(Exception):
    code = 404   # what the real library's ClientError carries for "model not found"


def test_unknown_model_moves_to_next(monkeypatch, assessment):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("SUMMARY_MODEL", "gemini-retired")
    real = FakeClient._generate

    def generate(self, model, contents, config):
        if model in ("gemini-retired", summ.FALLBACK_MODELS[0]):
            FakeClient.calls.append({"model": model})
            raise NotFound(f"models/{model} is not found")
        return real(self, model, contents, config)

    monkeypatch.setattr(FakeClient, "_generate", generate)
    text, by, note = summ.summarize(assessment)
    assert (text, by, note) == (CANNED, summ.FALLBACK_MODELS[1], "")
    tried = [c["model"] for c in FakeClient.calls if "model" in c]
    assert tried == ["gemini-retired", summ.FALLBACK_MODELS[0], summ.FALLBACK_MODELS[1]]


def test_all_models_unknown_says_so(monkeypatch, assessment):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    FakeClient.error = NotFound("not found")
    text, by, note = summ.summarize(assessment)
    assert by == "template" and "didn't recognise" in note and summ.FALLBACK_MODELS[-1] in note


@pytest.mark.parametrize("reply, error", [(None, None), ("  ", None), ("x", RuntimeError("429 quota"))])
def test_empty_reply_or_error_falls_back(monkeypatch, assessment, reply, error):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    FakeClient.reply, FakeClient.error = reply, error
    text, by, note = summ.summarize(assessment)
    assert (text, by) == (summ.template_summary(assessment), "template")
    assert ("429 quota" in note) if error else ("no text" in note)


def test_missing_library_says_so(monkeypatch, assessment):
    import builtins
    real_import = builtins.__import__

    def no_google(name, *args, **kwargs):   # pretend google-genai isn't installed
        if name.startswith("google"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(builtins, "__import__", no_google)
    text, by, note = summ.summarize(assessment)
    assert by == "template" and "isn't installed" in note


def test_switched_off_gives_no_note(monkeypatch, assessment):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    assert summ.summarize(assessment, use_llm=False)[2] == ""


class ServerBusy(Exception):
    code, status = 504, "DEADLINE_EXCEEDED"   # what Google sent back on Willy's live run


def test_busy_model_moves_to_next(monkeypatch, assessment):
    # One model times out on Google's side: the next one should be tried.
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    real = FakeClient._generate

    def generate(self, model, contents, config):
        if model == summ.FALLBACK_MODELS[0]:
            raise ServerBusy("504 DEADLINE_EXCEEDED. {'error': {...}}")
        return real(self, model, contents, config)

    monkeypatch.setattr(FakeClient, "_generate", generate)
    assert summ.summarize(assessment) == (CANNED, summ.FALLBACK_MODELS[1], "")


def test_all_busy_gives_a_short_plain_note(monkeypatch, assessment):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    FakeClient.error = ServerBusy("504 DEADLINE_EXCEEDED. {'error': {'code': 504, 'message': 'long...'}}")
    text, by, note = summ.summarize(assessment)
    assert by == "template"
    assert "busy or too slow (504 DEADLINE_EXCEEDED)" in note
    assert "{" not in note                     # no raw error dump on the page


def test_bad_key_stops_at_once(monkeypatch, assessment):
    class BadKey(Exception):
        code, status = 400, "INVALID_ARGUMENT"
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    FakeClient.error = BadKey("API key not valid")
    text, by, note = summ.summarize(assessment)
    assert by == "template" and "rejected the API key" in note
    # One retry of the same model without the thinking setting, then stop:
    # no point trying other models with a bad key.
    tried = [c["model"] for c in FakeClient.calls if "model" in c]
    assert tried == [summ.FALLBACK_MODELS[0]] * 2


@pytest.mark.parametrize("setting, expected_ms", [(None, 60_000), ("90", 90_000), ("abc", 60_000), ("2", 10_000)])
def test_timeout_setting(monkeypatch, assessment, setting, expected_ms):
    # The wait per model is 60 s by default, can be changed with
    # SUMMARY_TIMEOUT_S, ignores nonsense, and never drops below 10 s.
    # It matters because Google uses the same number as its own deadline.
    seen = {}
    real_init = FakeClient.__init__

    def init(self, api_key=None, http_options=None):
        seen["timeout"] = http_options.timeout
        real_init(self, api_key, http_options)

    monkeypatch.setattr(FakeClient, "__init__", init)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    if setting is None:
        monkeypatch.delenv("SUMMARY_TIMEOUT_S", raising=False)
    else:
        monkeypatch.setenv("SUMMARY_TIMEOUT_S", setting)
    summ.summarize(assessment)
    assert seen["timeout"] == expected_ms


def test_fast_settings_are_sent(monkeypatch, assessment):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    summ.summarize(assessment)
    call = FakeClient.calls[-1]
    assert call["model"] == "gemini-3.1-flash-lite"               # the quickest model first
    assert call["thinking"].thinking_level.value == "MINIMAL"      # skip the slow thinking step
    assert call["max_tokens"] == summ.MAX_SUMMARY_TOKENS          # short reply


def test_thinking_setting_per_model_family():
    from google.genai import types
    assert summ._thinking(types, "gemini-2.5-flash").thinking_budget == 0
    assert summ._thinking(types, "some-other-model") is None


def test_thinking_setting_refused_retries_without_it(monkeypatch, assessment):
    class BadRequest(Exception):
        code, status = 400, "INVALID_ARGUMENT"
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    real = FakeClient._generate

    def generate(self, model, contents, config):
        if config.thinking_config is not None:
            raise BadRequest("thinking_level is not supported for this model")
        return real(self, model, contents, config)

    monkeypatch.setattr(FakeClient, "_generate", generate)
    assert summ.summarize(assessment) == (CANNED, summ.FALLBACK_MODELS[0], "")


def test_same_result_reuses_the_summary(monkeypatch, assessment):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    first = summ.summarize(assessment)
    asked = len([c for c in FakeClient.calls if "model" in c])
    assert summ.summarize(assessment) == first                      # same answer...
    assert len([c for c in FakeClient.calls if "model" in c]) == asked   # ...without asking Gemini again
