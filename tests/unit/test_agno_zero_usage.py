"""Regression tests: the Agno wrapper keeps an explicit 0 in every token count.

Agno's ``Metrics`` reports each count as an int, where 0 means the provider reported zero
(no cache hit, no reasoning) rather than "not reported". Every other integration writes a
count only when it is ``is not None``; the Agno paths tested each count for truthiness, so
an explicit 0 never reached the span and read back as missing. The streamed path also
skipped ``cache_write_tokens`` altogether, which the non-streaming path records.
"""

from types import SimpleNamespace

from neatlogs.agno import _extract_usage, _finalize_model, _finalize_model_stream

PROMPT = "neatlogs.llm.token_count.prompt"
COMPLETION = "neatlogs.llm.token_count.completion"
TOTAL = "neatlogs.llm.token_count.total"
CACHE_READ = "neatlogs.llm.token_count.cache_read"
CACHE_WRITE = "neatlogs.llm.token_count.cache_write"
REASONING = "neatlogs.llm.token_count.reasoning"

ALL_COUNTS = (PROMPT, COMPLETION, TOTAL, CACHE_READ, CACHE_WRITE, REASONING)


class _Span:
    def __init__(self):
        self.attributes = {}

    def set_attribute(self, key, value):
        self.attributes[key] = value

    def set_status(self, *_args, **_kwargs):
        pass

    def end(self):
        pass


def _metrics(**counts):
    fields = {
        "input_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
        "cache_read_tokens": None,
        "cache_write_tokens": None,
        "reasoning_tokens": None,
    }
    fields.update(counts)
    return SimpleNamespace(**fields)


def test_an_explicit_zero_is_recorded_as_zero():
    response = SimpleNamespace(
        metrics=_metrics(
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
            cache_read_tokens=0,
            cache_write_tokens=0,
            reasoning_tokens=0,
        )
    )

    attributes = _extract_usage(response)

    for key in ALL_COUNTS:
        assert attributes[key] == 0


def test_a_count_the_provider_never_reported_stays_absent():
    attributes = _extract_usage(SimpleNamespace(metrics=_metrics()))

    assert attributes == {}


def test_a_zero_input_count_does_not_fall_through_to_the_alias():
    metrics = _metrics(input_tokens=0)
    metrics.prompt_tokens = None

    attributes = _extract_usage(SimpleNamespace(metrics=metrics))

    assert attributes[PROMPT] == 0


def test_a_zero_from_a_dict_metrics_is_recorded():
    response = SimpleNamespace(
        metrics={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    )

    attributes = _extract_usage(response)

    assert attributes[PROMPT] == 0
    assert attributes[COMPLETION] == 0
    assert attributes[TOTAL] == 0


def test_a_zero_from_a_model_response_is_recorded():
    span = _Span()
    result = SimpleNamespace(
        content="ok",
        response_usage=_metrics(
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
            cache_read_tokens=0,
            cache_write_tokens=0,
            reasoning_tokens=0,
        ),
    )

    _finalize_model(span, result)

    for key in ALL_COUNTS:
        assert span.attributes[key] == 0


def test_a_zero_from_a_streamed_response_is_recorded():
    span = _Span()
    chunks = [
        SimpleNamespace(
            content="hi",
            response_usage=_metrics(
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
                cache_read_tokens=0,
                reasoning_tokens=0,
            ),
        )
    ]

    _finalize_model_stream(span, chunks)

    assert span.attributes[PROMPT] == 0
    assert span.attributes[COMPLETION] == 0
    assert span.attributes[TOTAL] == 0
    assert span.attributes[CACHE_READ] == 0
    assert span.attributes[REASONING] == 0


def test_a_streamed_response_records_cache_write_like_the_non_streaming_path():
    span = _Span()
    chunks = [
        SimpleNamespace(
            content="hi",
            response_usage=_metrics(
                input_tokens=5, output_tokens=3, cache_write_tokens=11
            ),
        )
    ]

    _finalize_model_stream(span, chunks)

    assert span.attributes[CACHE_WRITE] == 11
