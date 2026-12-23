"""run() streams events instead of draining the whole run first.

The wrapper consumed the runner's generator up front and handed back
iter(collected), so callers saw nothing until the run finished and every event
produced before a failure was thrown away.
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


class _SyncRunner:
    app_name = "demo"

    def __init__(self, count, fail_after=None):
        self.produced = 0
        self._count = count
        self._fail_after = fail_after

    def run(self, *args, **kwargs):
        for index in range(self._count):
            if self._fail_after is not None and index == self._fail_after:
                raise RuntimeError("model-failure")
            self.produced += 1
            yield _event(f"event-{index}")


def test_run_is_lazy(span_exporter):
    runner = _SyncRunner(3)
    google_adk.wrap_google_adk(runner)

    stream = runner.run(user_id="u1", session_id="s1", new_message=None)
    assert runner.produced == 0

    first = next(stream)
    assert first.content.parts[0].text == "event-0"
    assert runner.produced == 1

    rest = list(stream)
    assert [event.content.parts[0].text for event in rest] == ["event-1", "event-2"]
    assert runner.produced == 3

    spans = [s for s in span_exporter.get_finished_spans() if s.name == "google_adk.runner.run"]
    assert len(spans) == 1
    assert spans[0].status.status_code.name == "OK"


def test_events_before_a_failure_are_delivered(span_exporter):
    runner = _SyncRunner(3, fail_after=1)
    google_adk.wrap_google_adk(runner)

    seen = []
    with pytest.raises(RuntimeError):
        for event in runner.run(user_id="u1", session_id="s1", new_message=None):
            seen.append(event.content.parts[0].text)

    assert seen == ["event-0"]

    spans = [s for s in span_exporter.get_finished_spans() if s.name == "google_adk.runner.run"]
    assert len(spans) == 1
    assert spans[0].status.status_code.name == "ERROR"
    assert [event for event in spans[0].events if event.name == "exception"]
