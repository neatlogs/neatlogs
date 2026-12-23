"""Declare a trace's input or output on its root span from anywhere inside the trace."""

import logging
import sys
from typing import Any, Optional

from opentelemetry import context as context_api
from opentelemetry import trace as otel_trace

logger = logging.getLogger(__name__)

TRACE_INPUT_KEY = "neatlogs.input.value"
TRACE_OUTPUT_KEY = "neatlogs.trace.output"


def _current_root() -> Optional[Any]:
    """The live root of the trace this code runs in, recorded by the active Client or ``init()``.

    A local span decides alone, even when it is sampled out: a LangGraph run around it is another
    trace. A parent in another service, or a span of another provider, says nothing about our root.
    """
    from .._wrap_utils import _NEATLOGS_PARENT_KEY, get_neatlogs_provider
    from .span_processor import live_trace_root

    provider = get_neatlogs_provider()
    for span in (context_api.get_value(_NEATLOGS_PARENT_KEY), otel_trace.get_current_span()):
        if span is None:
            continue
        span_context = span.get_span_context()
        if not span_context.is_valid or span_context.is_remote:
            continue
        resource = getattr(span, "resource", None)
        if resource is None or resource is getattr(provider, "resource", None):
            return live_trace_root(span, provider)
    # A LangGraph node traced only by the callback handler has no span of its own in the context.
    integration = sys.modules.get("neatlogs.langchain")
    node = integration.current_node_span() if integration else None
    return live_trace_root(node, provider) if node is not None else None


def _stamp_root(key: str, value: Any, label: str) -> None:
    try:
        root = _current_root()
        if root is None or not root.is_recording():
            return
        from .._wrap_utils import bound_text, serialize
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
