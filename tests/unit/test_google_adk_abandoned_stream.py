"""An ADK run whose event stream the caller abandons is not a finished run."""

import asyncio
import types

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from neatlogs.google_adk import _patch_run_async


class _FakeRunner:
    def __init__(self, events):
        self._events = events

    async def run_async(self, **kwargs):
        for event in self._events:
            yield event


def _event(text):
    part = types.SimpleNamespace(text=text)
    content = types.SimpleNamespace(parts=[part], role="model")
    return types.SimpleNamespace(content=content, author="agent", actions=None)


@pytest.fixture()
def exporter():
    provider = TracerProvider()
    sink = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(sink))
    from opentelemetry import trace

    trace.set_tracer_provider(provider)
    yield sink
    sink.clear()


def test_abandoning_the_event_stream_marks_the_run_cancelled(exporter):
    runner = _FakeRunner([_event("one"), _event("two"), _event("three")])
    _patch_run_async(runner)

    async def consume_one():
        agen = runner.run_async(new_message=types.SimpleNamespace(parts=[types.SimpleNamespace(text="hi")]))
        first = await agen.__anext__()
        await agen.aclose()  # the caller stops reading and closes the stream
        return first

    asyncio.run(consume_one())

    spans = [s for s in exporter.get_finished_spans() if "run_async" in s.name]
    assert spans, "the patched run_async recorded no span"
    attrs = dict(spans[0].attributes or {})
    assert attrs.get("neatlogs.stream.cancelled") is True
    assert spans[0].status.status_code.name != "ERROR"


def test_a_fully_consumed_stream_is_not_marked_cancelled(exporter):
    runner = _FakeRunner([_event("one"), _event("two")])
    _patch_run_async(runner)

    async def consume_all():
        out = []
        async for event in runner.run_async():
            out.append(event)
        return out

    events = asyncio.run(consume_all())
    assert len(events) == 2

    spans = [s for s in exporter.get_finished_spans() if "run_async" in s.name]
    attrs = dict(spans[0].attributes or {})
    assert "neatlogs.stream.cancelled" not in attrs
    assert spans[0].status.status_code.name != "ERROR"
