"""
Pydantic AI: a run_stream / iter whose context manager fails to open must not leak state.

``_StreamCtxWrapper.__aenter__`` and ``_IterCtxWrapper.__aenter__`` start the AGENT span,
attach it as current and set the re-entrancy guard before awaiting the SDK's own
``__aenter__``. When that await raises (a refused model request, a bad argument, an auth
error), ``async with`` never calls our ``__aexit__``, so:

- the AGENT span is never ended and never exported
- ``_agent_span_active`` stays True on this context, so every later ``run`` / ``run_sync``
  in the same task takes the "an agent span is already open" early return and is silently
  untraced
- the otel token is never detached, so later spans parent under the dead span

These tests pin the failure path for both wrappers, and that a run after the failure is
still traced.
"""

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from neatlogs import pydantic_ai as nl_pydantic_ai
from neatlogs._wrap_utils import set_neatlogs_provider

# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


@pytest.fixture
def span_exporter():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    set_neatlogs_provider(provider)
    yield exporter
    set_neatlogs_provider(None)
    provider.shutdown()


class _RefusingCM:
    """An async context manager that raises as soon as it is entered."""

    async def __aenter__(self):
        raise RuntimeError("stream refused")

    async def __aexit__(self, *exc):
        return False


class _Agent:
    """Minimal stand-in for a pydantic_ai Agent."""

    name = "test-agent"

    def run_stream(self, *args, **kwargs):
        return _RefusingCM()

    def iter(self, *args, **kwargs):
        return _RefusingCM()

    async def run(self, *args, **kwargs):
        return None


# ---------------------------------------------------------------------------
# The failure path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["run_stream", "iter"])
async def test_failed_open_ends_the_span_and_clears_the_guard(span_exporter, entry):
    agent = _Agent()
    if entry == "run_stream":
        nl_pydantic_ai._patch_run_stream(agent)
    else:
        nl_pydantic_ai._patch_iter(agent)

    with pytest.raises(RuntimeError):
        async with getattr(agent, entry)("hello"):
            pass

    spans = span_exporter.get_finished_spans()
    assert [s.name for s in spans] == [f"pydantic_ai.agent.{entry}"]
    assert spans[0].status.status_code.name == "ERROR"
    assert nl_pydantic_ai._agent_span_active.get() is False


@pytest.mark.asyncio
async def test_run_after_a_failed_stream_open_is_still_traced(span_exporter):
    agent = _Agent()
    nl_pydantic_ai._patch_run_stream(agent)
    nl_pydantic_ai._patch_run(agent)

    with pytest.raises(RuntimeError):
        async with agent.run_stream("hello"):
            pass

    await agent.run("hello")

    names = [s.name for s in span_exporter.get_finished_spans()]
    assert names == ["pydantic_ai.agent.run_stream", "pydantic_ai.agent.run"]
