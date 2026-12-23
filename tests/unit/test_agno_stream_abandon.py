"""Abandoning an agno sync stream must end its span.

run(stream=True) is wrapped in _AgnoStreamIter, which only finalized the span
after the underlying generator was exhausted. A caller that breaks out of the
loop and drops the iterator left the span open and the otel context attached.
"""

import gc

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from neatlogs import agno
from neatlogs._wrap_utils import set_neatlogs_provider


@pytest.fixture
def span_exporter():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    set_neatlogs_provider(provider)
    yield exporter
    set_neatlogs_provider(None)
    provider.shutdown()


class _Agent:
    name = "streamer"
    model = None

    def __init__(self, count):
        self._count = count

    def run(self, *args, **kwargs):
        for index in range(self._count):
            yield {"event": index}


def test_dropping_the_iterator_ends_the_span(span_exporter):
    agent = _Agent(3)
    agno._patch_agent(agent)

    stream = agent.run("hi", stream=True)
    first = next(stream)
    assert first == {"event": 0}

    del stream
    gc.collect()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "agno._agent.run"
    assert spans[0].attributes["neatlogs.stream.cancelled"] is True


def test_closing_the_iterator_ends_the_span(span_exporter):
    agent = _Agent(3)
    agno._patch_agent(agent)

    stream = agent.run("hi", stream=True)
    next(stream)
    stream.close()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes["neatlogs.stream.cancelled"] is True


def test_a_full_run_still_finalizes_normally(span_exporter):
    agent = _Agent(2)
    agno._patch_agent(agent)

    events = list(agent.run("hi", stream=True))

    assert [event["event"] for event in events] == [0, 1]
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert "neatlogs.stream.cancelled" not in spans[0].attributes
