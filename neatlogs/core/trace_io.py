"""Declare a trace's input or output on its root span from anywhere inside the trace."""

import logging
import sys
from typing import Any, Optional

from opentelemetry import trace as otel_trace

logger = logging.getLogger(__name__)

TRACE_INPUT_KEY = "neatlogs.input.value"
TRACE_OUTPUT_KEY = "neatlogs.trace.output"


def _current_span() -> Optional[Any]:
    from .._wrap_utils import _current_neatlogs_parent

    span = _current_neatlogs_parent() or otel_trace.get_current_span()
    if span is not None and span.get_span_context().is_valid:
        return span
    # A LangGraph node traced only by the callback handler has no ambient span.
    integration = sys.modules.get("neatlogs.langchain")
    return integration.current_node_span() if integration else None


def _stamp_root(key: str, value: Any, label: str) -> None:
    try:
        span = _current_span()
        if span is None:
            return
        from .._wrap_utils import bound_text, get_neatlogs_provider, serialize
        from .span_processor import live_trace_root

        # Only the active Client's (or init's) own trace: another project must never receive this.
        root = live_trace_root(span, get_neatlogs_provider())
        if root is None or not root.is_recording():
            return
        from .media import sanitize_media_payload

        text = sanitize_media_payload(value) if isinstance(value, str) else None
        root.set_attribute(key, bound_text(text) if isinstance(text, str) else serialize(value))
    except Exception as exc:  # never break the application
        logger.warning(f"[{label}] failed: {exc}")


def set_trace_input(value: Any) -> None:
    """Declare the trace's input on its root span, for example the user's message.

    Stamped as ``neatlogs.input.value``, which NeatLogs reads before any derived
    input. Works from any span inside the trace; a no-op outside one. Never raises.
    """
    _stamp_root(TRACE_INPUT_KEY, value, "set_trace_input")


def set_trace_output(value: Any) -> None:
    """Declare the trace's output on its root span, for example what the user receives.

    Stamped as ``neatlogs.trace.output``, which NeatLogs prefers over the derived
    output. Works from any span inside the trace; a no-op outside one. Never raises.
    """
    _stamp_root(TRACE_OUTPUT_KEY, value, "set_trace_output")
