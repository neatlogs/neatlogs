import asyncio
import sys
from types import ModuleType, SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from neatlogs import agno
from neatlogs._wrap_utils import set_neatlogs_provider


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["ainvoke", "_ainvoke_with_retry"])
@pytest.mark.parametrize("outcome", ["cancel", "ok", "error"])
async def test_model_terminal_paths(method, outcome, monkeypatch):
    # The production hook only needs the base class import for these stub models.
    base = ModuleType("agno.models.base")
    base.Model = type("BaseModel", (), {})
    monkeypatch.setitem(sys.modules, "agno.models.base", base)
    entered = asyncio.Event()
    marker = RuntimeError("provider error")

    async def invoke(self, *args, **kwargs):
        entered.set()
        if outcome == "cancel":
            await asyncio.Event().wait()
        if outcome == "error":
            raise marker
        return SimpleNamespace(content="ok", tool_calls=None)

    Model = type("OfflineModel", (), {method: invoke, "id": "offline-model"})
    agno._patch_model_class(Model)
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    set_neatlogs_provider(provider)
    try:
        task = asyncio.create_task(getattr(Model(), method)())
        await entered.wait()
        if outcome == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif outcome == "error":
            with pytest.raises(RuntimeError) as exc:
                await task
            assert exc.value is marker
        else:
            assert (await task).content == "ok"
        spans = exporter.get_finished_spans()
        assert len(spans) == 1, "model span was never ended"
        span = spans[0]
        assert (
            span.status.status_code.name
            == {"cancel": "UNSET", "ok": "OK", "error": "ERROR"}[outcome]
        )
        if outcome == "cancel":
            assert span.attributes["neatlogs.stream.cancelled"] is True
            assert not span.events
    finally:
        set_neatlogs_provider(None)
        provider.shutdown()
