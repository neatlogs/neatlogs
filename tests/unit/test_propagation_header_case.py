"""extract_trace_context accepts any header-name casing, like HTTP does."""

import pytest
from opentelemetry import trace as trace_api

from neatlogs.core.propagation import extract_trace_context

TRACE_ID = "4bf92f3577b34da6a3ce929d0e0bd736"
REMOTE = f"00-{TRACE_ID}-00f067aa0ba902b7-01"


def _active_trace_id():
    ctx = trace_api.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else None


@pytest.mark.parametrize("name", ["traceparent", "Traceparent", "TRACEPARENT"])
def test_extract_matches_header_name_case_insensitively(name):
    with extract_trace_context({name: REMOTE}):
        assert _active_trace_id() == TRACE_ID


def test_extract_accepts_list_values():
    with extract_trace_context({"Traceparent": [REMOTE]}):
        assert _active_trace_id() == TRACE_ID


def test_extract_without_header_is_passthrough():
    with extract_trace_context({"x-other": "1"}):
        assert _active_trace_id() is None
