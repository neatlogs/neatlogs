"""Cancelling an async openrouter call must end its span.

The chat and responses async wrappers only caught Exception. CancelledError is
a BaseException, so a cancelled send_async left the span open and never
exported it.
"""

import asyncio

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from neatlogs import openrouter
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


class _Chat:
    def __init__(self):
        self.release = asyncio.Event()

    async def send_async(self, *args, **kwargs):
        await self.release.wait()


class _Responses:
    def __init__(self):
        self.release = asyncio.Event()

    async def send_async(self, *args, **kwargs):
        await self.release.wait()


@pytest.mark.asyncio
async def test_cancelled_chat_send_ends_the_span(span_exporter):
    chat = _Chat()
    openrouter._patch_chat(chat)

    task = asyncio.create_task(chat.send_async(model="anthropic/claude-3.5-sonnet"))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    spans = [s for s in span_exporter.get_finished_spans() if s.name == "openrouter.chat.send"]
    assert len(spans) == 1
    assert spans[0].attributes["neatlogs.stream.cancelled"] is True
    assert not [event for event in spans[0].events if event.name == "exception"]


@pytest.mark.asyncio
async def test_cancelled_responses_send_ends_the_span(span_exporter):
    responses = _Responses()
    openrouter._patch_responses(responses)

    task = asyncio.create_task(responses.send_async(model="openai/gpt-4o"))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    spans = [s for s in span_exporter.get_finished_spans() if s.name == "openrouter.responses.send"]
    assert len(spans) == 1
    assert spans[0].attributes["neatlogs.stream.cancelled"] is True


@pytest.mark.asyncio
async def test_a_real_error_is_still_an_error(span_exporter):
    class _Failing:
        async def send_async(self, *args, **kwargs):
            raise ValueError("bad request")

    chat = _Failing()
    openrouter._patch_chat(chat)

    with pytest.raises(ValueError):
        await chat.send_async(model="anthropic/claude-3.5-sonnet")

    spans = [s for s in span_exporter.get_finished_spans() if s.name == "openrouter.chat.send"]
    assert len(spans) == 1
    assert spans[0].status.status_code.name == "ERROR"
