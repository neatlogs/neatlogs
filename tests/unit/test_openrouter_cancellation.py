import asyncio

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import neatlogs.openrouter as orr
from neatlogs import _wrap_utils


class _HangingResource:
    def send(self, **kwargs):
        raise NotImplementedError

    async def send_async(self, **kwargs):
        await asyncio.sleep(3600)


@pytest.fixture
def exporter():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    _wrap_utils.set_neatlogs_provider(provider)
    try:
        yield exporter
    finally:
        _wrap_utils.set_neatlogs_provider(None)
        provider.shutdown()


@pytest.mark.parametrize("patch", [orr._patch_chat, orr._patch_responses])
@pytest.mark.asyncio
async def test_cancelled_send_async_ends_its_span(exporter, patch):
    resource = _HangingResource()
    patch(resource)

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(resource.send_async(model="openai/gpt-4o", messages=[]), 0.05)

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes["neatlogs.stream.cancelled"] is True
