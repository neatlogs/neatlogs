"""Token usage on google adk runner spans.

adk attaches usage to the event itself (`event.usage_metadata`); the runner
wrapper only looked inside `event.actions`, so runner spans came out with no
token counts.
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


def _event(text, prompt_tokens, completion_tokens, total_tokens):
    content = SimpleNamespace(parts=[SimpleNamespace(text=text)])
    usage = SimpleNamespace(
        prompt_token_count=prompt_tokens,
        candidates_token_count=completion_tokens,
        total_token_count=total_tokens,
    )
    return SimpleNamespace(
        content=content,
        author="assistant",
        usage_metadata=usage,
        actions=SimpleNamespace(),
    )


class _SyncRunner:
    app_name = "demo"

    def __init__(self, events):
        self._events = events

    def run(self, *args, **kwargs):
        yield from self._events


class _AsyncRunner:
    app_name = "demo"

    def __init__(self, events):
        self._events = events

    async def run_async(self, *args, **kwargs):
        for event in self._events:
            yield event


def test_sync_run_records_usage_from_the_event(span_exporter):
    runner = _SyncRunner([_event("one", 8, 5, 13), _event("two", 4, 2, 6)])
    google_adk.wrap_google_adk(runner)

    list(runner.run(user_id="u1", session_id="s1", new_message=None))

    spans = [s for s in span_exporter.get_finished_spans() if s.name == "google_adk.runner.run"]
    assert len(spans) == 1
    attrs = spans[0].attributes
    assert attrs["neatlogs.llm.token_count.prompt"] == 12
    assert attrs["neatlogs.llm.token_count.completion"] == 7
    assert attrs["neatlogs.llm.token_count.total"] == 19


@pytest.mark.asyncio
async def test_async_run_records_usage_from_the_event(span_exporter):
    runner = _AsyncRunner([_event("one", 8, 5, 13)])
    google_adk.wrap_google_adk(runner)

    async for _ in runner.run_async(user_id="u1", session_id="s1", new_message=None):
        pass

    spans = [
        s for s in span_exporter.get_finished_spans() if s.name == "google_adk.runner.run_async"
    ]
    assert len(spans) == 1
    attrs = spans[0].attributes
    assert attrs["neatlogs.llm.token_count.prompt"] == 8
    assert attrs["neatlogs.llm.token_count.completion"] == 5
    assert attrs["neatlogs.llm.token_count.total"] == 13
