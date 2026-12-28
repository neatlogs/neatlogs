"""Regression tests: zero token counts from OpenAI Agents usage are real data.

``_set_usage`` resolved counts with ``or`` and guarded the span attributes
with truthiness, so an explicit ``input_tokens=0`` fell back to a stale
``prompt_tokens`` alias (or vanished), a zero completion count was dropped,
and the derived total was skipped whenever either side was zero.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from neatlogs.openai_agents import _set_usage


class _FakeSpan:
    def __init__(self) -> None:
        self.attributes: dict[str, Any] = {}

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value


def test_zero_counts_preserved_and_not_replaced_by_alias() -> None:
    span = _FakeSpan()
    _set_usage(
        span,
        {
            "input_tokens": 0,
            "prompt_tokens": 99,
            "output_tokens": 0,
            "completion_tokens": 88,
            "total_tokens": 0,
        },
    )
    assert span.attributes == {
        "neatlogs.llm.token_count.prompt": 0,
        "neatlogs.llm.token_count.completion": 0,
        "neatlogs.llm.token_count.total": 0,
    }


def test_total_derived_when_one_side_is_zero() -> None:
    span = _FakeSpan()
    _set_usage(span, SimpleNamespace(input_tokens=0, output_tokens=5, total_tokens=None))
    assert span.attributes == {
        "neatlogs.llm.token_count.prompt": 0,
        "neatlogs.llm.token_count.completion": 5,
        "neatlogs.llm.token_count.total": 5,
    }


def test_missing_counts_stay_absent() -> None:
    span = _FakeSpan()
    _set_usage(span, {"input_tokens": None, "output_tokens": 3})
    assert span.attributes == {"neatlogs.llm.token_count.completion": 3}
