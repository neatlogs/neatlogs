"""Explicit zero token counts from pydantic-ai and crewai should reach the span."""

from types import SimpleNamespace

from neatlogs.crewai import _extract_token_usage
from neatlogs.pydantic_ai import _extract_usage


def test_pydantic_ai_zero_counts_are_recorded():
    usage = SimpleNamespace(input_tokens=0, output_tokens=0, total_tokens=0)
    assert _extract_usage(SimpleNamespace(usage=usage)) == {
        "neatlogs.llm.token_count.prompt": 0,
        "neatlogs.llm.token_count.completion": 0,
        "neatlogs.llm.token_count.total": 0,
    }


def test_pydantic_ai_zero_alias_is_not_replaced():
    # A provider that reports request_tokens=0 has said something; prompt_tokens is a stale alias.
    usage = SimpleNamespace(request_tokens=0, prompt_tokens=7, response_tokens=0, completion_tokens=9)
    attrs = _extract_usage(SimpleNamespace(usage=usage))
    assert attrs["neatlogs.llm.token_count.prompt"] == 0
    assert attrs["neatlogs.llm.token_count.completion"] == 0


def test_pydantic_ai_missing_counts_stay_absent():
    usage = SimpleNamespace(input_tokens=None, output_tokens=3)
    assert _extract_usage(SimpleNamespace(usage=usage)) == {"neatlogs.llm.token_count.completion": 3}


def test_crewai_zero_counts_are_recorded():
    result = SimpleNamespace(token_usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cached_tokens": 0})
    assert _extract_token_usage(result) == {
        "neatlogs.llm.token_count.prompt": 0,
        "neatlogs.llm.token_count.completion": 0,
        "neatlogs.llm.token_count.total": 0,
        "neatlogs.llm.token_count.cache_read": 0,
    }


def test_crewai_missing_counts_stay_absent():
    assert _extract_token_usage(SimpleNamespace(token_usage={"completion_tokens": 4})) == {
        "neatlogs.llm.token_count.completion": 4
    }
