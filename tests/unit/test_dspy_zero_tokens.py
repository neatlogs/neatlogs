"""Explicit zero token counts from a DSPy LM response should reach the span."""

from types import SimpleNamespace

from neatlogs.dspy import _finalize_lm


class _Span:
    def __init__(self):
        self.attributes = {}

    def set_attribute(self, key, value):
        self.attributes[key] = value

    def set_status(self, *args, **kwargs):
        pass

    def end(self):
        pass


def _lm(usage):
    return SimpleNamespace(history=[{"response": SimpleNamespace(usage=usage)}])


def test_zero_token_counts_are_recorded():
    span = _Span()
    _finalize_lm(span, _lm(SimpleNamespace(prompt_tokens=0, completion_tokens=0, total_tokens=0)), ["ok"], 1.0)
    assert span.attributes["neatlogs.llm.token_count.prompt"] == 0
    assert span.attributes["neatlogs.llm.token_count.completion"] == 0
    assert span.attributes["neatlogs.llm.token_count.total"] == 0


def test_zero_cache_and_reasoning_counts_are_recorded():
    span = _Span()
    usage = SimpleNamespace(
        prompt_tokens=11,
        completion_tokens=7,
        total_tokens=18,
        prompt_tokens_details=SimpleNamespace(cached_tokens=0),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
    )
    _finalize_lm(span, _lm(usage), ["ok"], 1.0)
    assert span.attributes["neatlogs.llm.token_count.cache_read"] == 0
    assert span.attributes["neatlogs.llm.token_count.reasoning"] == 0


def test_missing_counts_stay_absent():
    span = _Span()
    _finalize_lm(span, _lm(SimpleNamespace(prompt_tokens=5)), ["ok"], 1.0)
    assert span.attributes["neatlogs.llm.token_count.prompt"] == 5
    assert "neatlogs.llm.token_count.completion" not in span.attributes
