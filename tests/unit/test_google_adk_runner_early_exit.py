"""Early exit from a wrapped google adk runner is not a failure.

Closing the wrapped async generator (a plain `break` in the caller, or the
consumer being cancelled) throws GeneratorExit/CancelledError into it. The
wrapper recorded that as an exception and ended the span with status ERROR.
"""

from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from neatlogs import google_adk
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


def _event(text):
    return SimpleNamespace(
        content=SimpleNamespace(parts=[SimpleNamespace(text=text)]),
        author="assistant",
        actions=SimpleNamespace(),
    )


class _AsyncRunner:
    app_name = "demo"

    def __init__(self, events, fail_after=None):
        self._events = events
        self._fail_after = fail_after

    async def run_async(self, *args, **kwargs):
        for index, event in enumerate(self._events):
            if self._fail_after is not None and index == self._fail_after:
                raise RuntimeError("model-failure")
            yield event


@pytest.mark.asyncio
async def test_break_out_of_run_async_is_not_an_error(span_exporter):
    runner = _AsyncRunner([_event("one"), _event("two")])
    google_adk.wrap_google_adk(runner)

    agen = runner.run_async(user_id="u1", session_id="s1", new_message=None)
    first = await agen.__anext__()
    assert first.content.parts[0].text == "one"
    await agen.aclose()

    spans = [
        s for s in span_exporter.get_finished_spans() if s.name == "google_adk.runner.run_async"
    ]
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code.name != "ERROR"
    assert not [event for event in span.events if event.name == "exception"]
    assert span.attributes["neatlogs.stream.cancelled"] is True


@pytest.mark.asyncio
async def test_a_real_failure_is_still_an_error(span_exporter):
    runner = _AsyncRunner([_event("one"), _event("two")], fail_after=1)
    google_adk.wrap_google_adk(runner)

    with pytest.raises(RuntimeError):
        async for _ in runner.run_async(user_id="u1", session_id="s1", new_message=None):
            pass

    spans = [
        s for s in span_exporter.get_finished_spans() if s.name == "google_adk.runner.run_async"
    ]
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code.name == "ERROR"
    assert [event for event in span.events if event.name == "exception"]
