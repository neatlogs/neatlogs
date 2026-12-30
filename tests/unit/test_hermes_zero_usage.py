from neatlogs.hermes_plugin import _set_usage


class FakeSpan:
    def __init__(self):
        self.attrs = {}

    def set_attribute(self, key, value):
        self.attrs[key] = value


def test_explicit_zero_cache_and_reasoning_recorded():
    span = FakeSpan()
    _set_usage(span, {"prompt_tokens": 0, "completion_tokens": 0, "cache_read_tokens": 0, "reasoning_tokens": 0})
    assert span.attrs["neatlogs.llm.token_count.cache_read"] == 0
    assert span.attrs["neatlogs.llm.token_count.reasoning"] == 0


def test_missing_cache_and_reasoning_absent():
    span = FakeSpan()
    _set_usage(span, {"prompt_tokens": 3, "completion_tokens": 2})
    assert "neatlogs.llm.token_count.cache_read" not in span.attrs
    assert "neatlogs.llm.token_count.reasoning" not in span.attrs
