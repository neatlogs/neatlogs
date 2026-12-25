"""Cancelled Pydantic AI model/tool calls must end their spans as cancelled."""

import asyncio
import sys
import types

import pytest
from opentelemetry.trace import StatusCode

import neatlogs.pydantic_ai as integration


def _install_fake_pydantic_ai(monkeypatch):
    package = types.ModuleType("pydantic_ai")
    models = types.ModuleType("pydantic_ai.models")

    class Model:
        model_name = "fake-model"

        async def request(self, messages, *args, **kwargs):
            await asyncio.Event().wait()

        def request_stream(self, messages, *args, **kwargs):
            raise AssertionError("not used")

    models.Model = Model
    toolsets = types.ModuleType("pydantic_ai.toolsets")
    function = types.ModuleType("pydantic_ai.toolsets.function")

    class FunctionToolset:
        async def call_tool(self, name, tool_args, ctx, tool, *args, **kwargs):
            await asyncio.Event().wait()

    function.FunctionToolset = FunctionToolset
    monkeypatch.setitem(sys.modules, "pydantic_ai", package)
    monkeypatch.setitem(sys.modules, "pydantic_ai.models", models)
    monkeypatch.setitem(sys.modules, "pydantic_ai.toolsets", toolsets)
    monkeypatch.setitem(sys.modules, "pydantic_ai.toolsets.function", function)
    return Model, FunctionToolset


@pytest.fixture
def fake_classes(monkeypatch, tracer_provider):
    monkeypatch.setattr(integration, "get_tracer", lambda: tracer_provider.get_tracer("test"))
    return _install_fake_pydantic_ai(monkeypatch)


async def _cancel(coro):
    task = asyncio.create_task(coro)
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_cancelled_model_request_ends_span(fake_classes, in_memory_span_exporter):
    model_cls, _ = fake_classes
    integration._patch_model_class(model_cls)

    await _cancel(model_cls().request([]))

    spans = in_memory_span_exporter.get_finished_spans()
    assert [span.name for span in spans] == ["pydantic_ai.model.request"]
    assert spans[0].attributes["neatlogs.stream.cancelled"] is True
    assert spans[0].status.status_code is StatusCode.UNSET
    assert spans[0].events == ()


@pytest.mark.asyncio
async def test_cancelled_tool_call_ends_span(fake_classes, in_memory_span_exporter):
    _, toolset_cls = fake_classes
    integration._patch_toolset_class()

    await _cancel(toolset_cls().call_tool("lookup", {}, None, None))

    spans = in_memory_span_exporter.get_finished_spans()
    assert [span.name for span in spans] == ["pydantic_ai.tool.lookup"]
    assert spans[0].attributes["neatlogs.stream.cancelled"] is True
    assert spans[0].status.status_code is StatusCode.UNSET
    assert spans[0].events == ()


@pytest.mark.asyncio
async def test_model_error_still_ends_error_span(fake_classes, in_memory_span_exporter):
    model_cls, _ = fake_classes

    async def failing_request(self, messages, *args, **kwargs):
        raise ValueError("boom")

    model_cls.request = failing_request
    integration._patch_model_class(model_cls)

    with pytest.raises(ValueError, match="boom"):
        await model_cls().request([])

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code is StatusCode.ERROR
    assert "neatlogs.stream.cancelled" not in spans[0].attributes


@pytest.mark.asyncio
async def test_cancelled_run_stream_exit_is_not_an_error(
    monkeypatch, tracer_provider, in_memory_span_exporter
):
    monkeypatch.setattr(integration, "get_tracer", lambda: tracer_provider.get_tracer("test"))

    class Cm:
        async def __aenter__(self):
            return object()

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return False

    wrapper = integration._StreamCtxWrapper(Cm(), {})
    await wrapper.__aenter__()
    with pytest.raises(asyncio.CancelledError):
        try:
            raise asyncio.CancelledError
        except asyncio.CancelledError as exc:
            await wrapper.__aexit__(type(exc), exc, exc.__traceback__)
            raise

    spans = in_memory_span_exporter.get_finished_spans()
    assert [span.name for span in spans] == ["pydantic_ai.agent.run_stream"]
    assert spans[0].attributes["neatlogs.stream.cancelled"] is True
    assert spans[0].status.status_code is StatusCode.UNSET
    assert spans[0].events == ()
