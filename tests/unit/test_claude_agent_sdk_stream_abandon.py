"""
Claude Agent SDK: a run that stops early, or is cancelled, must still end its spans.

``_TracingQuery.__anext__`` finalizes on ``StopAsyncIteration`` and on ``Exception``. A
cancelled iteration raises ``asyncio.CancelledError``, which is a ``BaseException``, so it
went straight past the handler: the orchestrator span (and any open tool spans) were never
ended and never exported. A consumer that breaks out of the loop and closes the query left
the same spans open, because ``aclose`` was forwarded to the SDK object without finalizing
anything on our side.

These tests pin the three endings: normal completion (unchanged), an early close, and a
cancelled task.
"""

import asyncio

import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from neatlogs._wrap_utils import set_neatlogs_provider
from neatlogs.claude_agent_sdk import _TracingQuery

# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


@pytest.fixture
def tracing():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    set_neatlogs_provider(provider)
    yield provider, exporter
    set_neatlogs_provider(None)
    provider.shutdown()


def _assistant(text="ok"):
    return {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}


class _Query:
    """Stand-in for the SDK's Query object: an async-iterable with an ``aclose``."""

    def __init__(self, messages, gate=None):
        self._messages = list(messages)
        self._gate = gate
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._gate is not None:
            await self._gate.wait()
        if not self._messages:
            raise StopAsyncIteration
        return self._messages.pop(0)

    async def aclose(self):
        self.closed = True


def _wrap(provider, query, prompt="hello"):
    tracer = provider.get_tracer("test")
    span = tracer.start_span("claude_agent.query", attributes={"neatlogs.span.kind": "agent"})
    ctx = otel_trace.set_span_in_context(span)
    return _TracingQuery(query, span, ctx, tracer, {"text": prompt})


def _root_spans(exporter):
    return [
        s
        for s in exporter.get_finished_spans()
        if s.attributes.get("neatlogs.span.kind") == "agent"
    ]


# ---------------------------------------------------------------------------
# The three endings
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_completed_run_still_ends_ok(tracing):
    provider, exporter = tracing
    query = _Query([_assistant(), _assistant()])

    async for _ in _wrap(provider, query):
        pass

    spans = _root_spans(exporter)
    assert [s.name for s in spans] == ["claude_agent.query"]
    assert spans[0].status.status_code.name == "OK"
    assert "neatlogs.stream.cancelled" not in spans[0].attributes


@pytest.mark.asyncio
async def test_early_close_ends_the_span_as_cancelled(tracing):
    provider, exporter = tracing
    inner = _Query([_assistant(), _assistant()])
    query = _wrap(provider, inner)

    async for _ in query:
        break
    await query.aclose()

    spans = _root_spans(exporter)
    assert [s.name for s in spans] == ["claude_agent.query"]
    assert spans[0].attributes["neatlogs.stream.cancelled"] is True
    assert inner.closed is True


@pytest.mark.asyncio
async def test_cancelled_iteration_ends_the_span(tracing):
    provider, exporter = tracing
    gate = asyncio.Event()
    query = _wrap(provider, _Query([_assistant()], gate=gate))

    async def consume():
        async for _ in query:
            pass

    task = asyncio.create_task(consume())
    await asyncio.sleep(0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    spans = _root_spans(exporter)
    assert [s.name for s in spans] == ["claude_agent.query"]
    assert spans[0].attributes["neatlogs.stream.cancelled"] is True
    assert not [event for event in spans[0].events if event.name == "exception"]
